"""Read CUDA with clang, through the libclang library from PyPI (`libclang_tree`).

clang parses the candidate's text and reports a typed syntax tree: macros
expanded, names resolved to their declarations, every implicit conversion
spelled out. This module turns that report into a small tree of `Node`s, the
kernel language the lifter (`kernels`) gives a meaning to. It is a whitelist:
a declaration, statement, expression, type or conversion that is not listed
here is refused, so nothing is read that the lifter does not understand.

What this trusts: that clang reads the text the way NVRTC compiles it. To keep
the two from seeing different programs, the preprocessor is limited to
object-like `#define` of a name that is no C++ keyword, the only names with
two leading underscores are CUDA's own, and the built-in functions and
variables are the ones declared in `PRELUDE`, recognized by declaration and
not by spelling. A macro may give a number, a type or an initializer (`#define N 4`,
`#define scalar_t float`); it may not write the name of a variable, a parameter or a field
(`#define TWO float p, q`, `#define b a, const float* b`): every name one expansion writes
is at the one place of the expansion, which is how the reader tells declarations apart, and a
use could be bound to the wrong one. `libclang_tree` refuses such a declaration, and two
declarations of one id, with a message that names the macro.

The tree:

    function   Node("function", kind, name, (params..., body))    kind: "global" | "device"
    statements decl, assign, for, if, return, block, sync, eval
    values     int, float, var, thread, unary, binary, convert, index, call, select,
               member, deref, addr, decay, cast

Every value carries its C type: "int", "uint", "long", "bool", "float", "float*",
"const float*", "int*", "const int*", "float[N]", or "const float**" (a table of
peer pointers, on several GPUs). "float" is every floating type
(float, double, __half, __nv_bfloat16): each holds a real. What a pointer parameter's
elements are stored as is kept apart, on the parameter (`element`). "long" is `long` and
`long long`, read as one signed integer of 64 bits. `long long` is that everywhere. `long` is
that with NVRTC on Linux and 32 bits on Windows, where `long < unsigned` is compared as
unsigned; so a text that has a value of type `long`, `unsigned long` or a pointer to either
(under any typedef) is launched only where NVRTC confirms `sizeof(long) == 8`
(`Unit.plain_long`, `kernels.Plan.assumes`). "uint" is `unsigned int`, `unsigned long` and
`unsigned long long`, read as the natural numbers up to INT_MAX, which the three agree with;
whatever C++ would wrap (a subtraction that may go below zero, the unary minus of one, an integer that
may be negative converted to one) the lifter refuses. The lifter keeps every
integer at or below INT_MAX in size, positive or negative, where int and the wider type agree.
A pointer to an integer is an index buffer, whatever its type is among `signed char`, `unsigned
char`, `short`, `unsigned short`, `int`, `unsigned int`, `long`, `unsigned long`, `long long` and
`unsigned long long` (`const int64_t*` after `typedef long long int64_t;`, or `typedef long
int64_t;`: the name is replaced by its type, `resolve`). A plain `char`, a `bool` and any other
integer type are refused with a message naming the type, and so is an `int64_t` that comes from
`<cuda/std/cstdint>` or a host header, which the reader does not read: the port writes the
typedef. The elements of such a buffer are as wide as its type (the element on the parameter:
"int8" to "int64", "uint8" to "uint64"), so the launcher knows how many bytes they are; a load is
read as an int, so the index it gives is checked against the buffer it picks from, and the
spec's bound for the buffer must be one the type holds. A pointer to one integer type is never
converted to a pointer to another (`(const long*)p` on a `const long long*` is refused: the
casts below). `nullptr` is read as the null pointer: `p == nullptr` and `p != nullptr`
are decided (a kernel's buffer or a thread's own memory is never null, and the literal
`nullptr` is); a pointer is compared with nothing else, and a null pointer is not read through.

`__restrict__` is read on a pointer parameter of a `__global__` kernel or of a `__device__`
function: `T* __restrict__ p`, `const T* __restrict__ p`, `T* const __restrict__ p`, with any
return type, `inline`, `static`, `__forceinline__`, `__launch_bounds__(N)` and any spelling of
`T` (`int64_t`, `long long`, `double`, `__half`, `unsigned`, `float2`, a struct, a name a typedef
gives; not a macro: the text stage refuses a head with the word whose parameter list names any macro
of the text, since a macro can add, drop or rename the parameters and then the word is on another
one than the text shows, `_restrict_spots`). The text stage (`without_compiler_hints`) does not look at `T`: it blanks the
word where it follows the `*` of a parameter, and clang reads the rest. The parameter is accepted
only if clang calls it a pointer to a type the reader reads (a floating type, one of the
integers above, a struct), and not a pointer to a pointer; for any other type the text is
refused with that type named (`unsupported type ... the parameter is __restrict__`). On a
kernel's parameters the word is blanked and means nothing more: every launch binds distinct
buffers. On a helper the caller picks the pointers, so the promise holds only if no buffer that
the call can write is reached by a second pointer parameter, and the lifter checks each call
(`_Kernel._restrict_arguments`): each pointer argument is into a buffer of the kernel, and a
buffer reached by two pointer parameters, one `__restrict__` and one not `const`, is refused;
this is by buffer, whatever the pointee types (two disjoint ranges of one written buffer are
refused too). Anywhere else (a local, a value, a reference, a pointer to a pointer, a macro that
hides the word) `__restrict__` is refused.

Structs. A struct is read as its cells (`Record`): its fields in the order they are
declared, each a float, an int, an unsigned, a struct, or an array of those, every cell
four bytes, with no padding anywhere. clang lays the struct out by the same C++ rules
NVRTC follows; a struct whose size or alignment is not what its cells add up to is refused
(`_Reader.record`), and so is one with a base, a method, a bit-field, a member initializer
or a `mutable` field. (The last two are asked of clang's declaration and not of the
spelling, which a macro can hide, and of the struct as a whole: it is a POD without mutable
fields.) A struct does not take the name of a macro or of anything CUDA declares. Its types are "struct S", "struct S*", "const struct S*", "struct S&",
"const struct S&" and "struct S[N]" (an array inside a struct). `S v;` and `S v = e;`
declare one; `v.f`, `p->f` (`member`), `*p` (`deref`), `&v` (`addr`), an array field used
as a pointer (`decay`), `p[i]` and `p + i` name its parts; `a = b` copies it, as does
passing or returning it by value and `S(v)`. `static constexpr int` members are the
integers their initializers fold to. `float2` and `int4` are the structs CUDA declares
(`PRELUDE`, with the alignments of CUDA's own headers).

`reinterpret_cast<V*>(p)` (`cast`) is the same address read as another type, between
pointers to float (the four-byte type itself) and pointers to structs: both are made of
four-byte cells, so the cells p points at are the cells of a V, one for one. NVRTC compiles
a load through one of these types after a store through another as a load of what was
stored (it does no type-based alias analysis; tests/test_structs.py holds the PTX that shows
it).

Casts. No other cast changes what a pointer points at, and no cast takes a const away: a C
cast, a functional cast or a `static_cast` is read where it converts a number, leaves the
type as it is, or adds a const, and nowhere else (`(float2*)p` for a `const float2* p`, or
`(float2&)v` for a const v, is refused); `const_cast` is not read. A cast is a value: it is
not assigned to and its address is not taken, which only a cast to a reference allows. So
const keeps its word: what a function reaches only through a pointer or a reference to
const, it does not write. `place` refuses an assignment whose way to the place goes through
anything const, whatever let it through.

Names for types. `typedef T name;` and `using name = T;`, at the top level or in a
function, name a scalar type or a struct, never a pointer, an array or a const type. A
name is declared once in the whole text (or again as the same type), and it is the name of
nothing else: not of a struct, a function or a macro of the text, nor of anything CUDA
declares (`dim3`, `float4`). So it means one type wherever it is written.

References. A parameter may be `S&` or `const S&` for a struct S, and nothing else is a
reference: no reference to a scalar, no local reference, no function returning one. So a
reference always names a struct, and the lifter binds it to the struct the argument names.
C++ leaves the order of the operands of one expression open, so a call that is passed a
struct it could write (through `S&` or `S*`) is read only as a statement of its own, where
there is nothing to order it against. That is a rule on types. The lifter holds every call
to the same by what it does, whatever it is passed (`kernels._Kernel.access`): a call inside
an expression does not write a struct or an array of its caller's that the expression uses
elsewhere, and a call where C++ may not evaluate it exactly once (an arm of `?:`, the right
side of `&&` or `||`, the condition or increment of a loop) writes nothing of its caller's
and stores nothing.

Tensor accessors. A kernel parameter may be a class that frameworks pass by value to name a
buffer (PyTorch's PackedTensorAccessor32): a root class that holds a pointer to float or int
first and then arrays of int, and public classes derived from it that add nothing but names
for types. It is a POD (no constructor, virtual method or initializer) laid out as the
pointer at byte 0 and the ints after it, `size` bytes aligned to 8, which is checked against
clang's own layout and again by NVRTC (`kernels.Plan.assumes`). The parameter is read as that
pointer, the buffer it is bound to. The one member a kernel may use is a method whose body is
`return data_;`, the pointer field: `p.data()` is the parameter's buffer. Any other method,
a field, or a copy of the accessor is refused. The kernel never reads the sizes and strides,
so what they hold cannot change what it computes. The launcher does not build the struct yet
and refuses to run a launch that takes one (`gpu.py`). `__host__` is CUDA's own word and means
nothing on the device.

`__launch_bounds__(N)` on a kernel (`__global__ void __launch_bounds__(N) name(`, N an
expression of decimal int literals and `+ - *`, comparisons and `?:`) makes the GPU stop a
launch of more than N threads a block. It changes what the compiler may assume and not what a
launch that runs computes, so it is read as nothing, and a launch line with a bigger block is
refused (`launch_bounds`). The bound is read from the text as written, so `name` must be the
kernel's own name, the one clang reads it by and no macro; and a literal with a leading zero
is refused, since C++ reads `010` as 8.

`__ldg(p)` is `*p` for the four overloads in `PRELUDE` (CUDA declares more). The lifter
adds what the instruction asks: that no thread of the launch writes that memory.

CUDA's own math and warp functions (`_Reader.cuda_math`), read for floats passed as floats: no
argument may be converted, because NVRTC has `max` for every number type and `__shfl_xor_sync`
for ints and half floats too, and a converted argument may call another overload. `max(a, b)` is
`fmaxf`, `__expf(x)` is `expf` and `__fdividef(a, b)` is `a / b`: the real functions, as every
float operation here is (the faster and less accurate way the GPU computes the last two is not
part of the claim). `__int_as_float(0x7f800000U)` is infinity (`Node("inf")`) and no other bits
are read; the lifter lets it stand only as the start of a maximum (`-CUDART_INF_F`, or `-1 * CUDART_INF_F` with
-1 an int, a long or a float: `(unsigned)-1 * CUDART_INF_F` is +infinity on the GPU and is refused).
`__shfl_xor_sync(0xffffffff, v, k)` with a float `v` and an integer `k`, and with the width 32 if
one is given, is a call the lifter reads lane by lane (`kernels._Warps`); another mask or width
is refused there (a mask is the literal 0xffffffff or a parameter that holds it, the width 32 or
`warpSize`). `__inline__` is `inline`. `x <<= n` and `x >>= n` are read as statements (they step the
counter of a lane's loop, `kernels._Kernel.stepped`); as an assignment to anything else the lifter
refuses them.

Warp-softmax readings (PyTorch's `softmax_warp_forward`; each a class, listed in `kernels`):
`namespace std { using namespace ::cuda::std; using ::exp; }` after `#include <cuda/std/limits>` is the one
spelling of that line that is blanked (the `PRELUDE` declares `std::numeric_limits<float>` with `infinity()`
and `quiet_NaN()` and `std::exp`: `Node("inf")`, `Node("nan")` and `expf`); `warpSize` is the constant 32; a
default argument of an int or unsigned parameter of a `__device__` function is the constant it
folds to (`CXXDefaultArgExpr`: `libclang_tree` marks the argument libclang leaves out of the call, and the
call takes the default); a struct with one non-static, non-virtual `operator()` and nothing else is a functor
(`functor`) and `Name r; r(a, b)` is a call of it; `constexpr` scalar locals with an initializer; `float
a[N] { x };` and `float a[M][N]` (read as `float[M*N]`, the index checked on each axis: `inrange`);
`const bool* p = nullptr;` as a local and nothing else of that type (a null pointer moved by `+=` is read
by no one, and one stored through is refused by the lifter); `nan` and `inrange`, which are no C++ but the
reader's own words for what `quiet_NaN()` and an index checked on each axis of a 2-D array become; and
`break`, which only the lifter gives a meaning to. Anything not named here is refused as it was.

Lambdas passed to function templates. `auto add = [&acc, k](const float& v) { acc += k * v; };` is a
closure, and a function template `template <class Op> __device__ void each(..., Op&& op)` that is
passed one is read as the function clang instantiates it into (`libclang_tree` hands over the
specialization a call names). A closure captures float locals by reference (`&acc`: a one-cell
array the lambda's body and the function that was passed it both write) and floats by value
(`k`: a parameter of the lambda's function, passed a copy); it takes `float`, `const float&` or a
struct and is not `mutable`, has no default capture (`[&]`, `[=]`) and no init-capture, and
captures no int or pointer. It is called by the name of the variable or parameter that holds it
(`op(in[i])`); it is not copied, stored or returned. A template instance is read only for the
closures it is passed, once for each combination; a template with no closure parameter is refused,
and so is one clang has no definition of. A `const float&` parameter of a `__device__` function is
a float that the call does not write: it is refused where the argument names an element of the
thread's own array, a struct field or a buffer the kernel writes, because C++ would then see the
write through the other name. `constexpr` scalar locals and `bool` locals that every thread
decides alike are folded, a `__shared__ float s;` is `s[0]`, and `sizeof(T)` and `alignof(T)` are 4
for T written out as `float`, `int` or `unsigned`, and refused for any other type or expression (the
classes that the prelude models have another size in their headers).

Addresses. `reinterpret_cast<uintptr_t>(p)`, with `uintptr_t` a typedef of `unsigned long long`,
of a pointer to a float, int or struct, is an address (type "addr"): it is only masked by a
constant (`a & 15`, which is a number) or kept in a local of its own, and never converted to
another integer, passed on, added to or compared. What is known of it is that the launcher's buffers
start at a multiple of 16 bytes and that an element is four bytes, so `a & m` is the remainder of four
times the element offset, for a mask m of at most 15 (`kernels.ALIGNED`); a bigger mask is refused,
and so is a remainder that is not the same for every thread and block, because a branch on it
cannot then be decided. A kernel that reads an address is launched only where `gpu.GpuProgram`
places every buffer on 16 bytes and checks it (`Plan.alignment`). The local that holds an address is
declared `uintptr_t`, or another name for an `unsigned long long`; a 64-bit unsigned number that is not
an address is read as "uint" is, above.

Library headers. `#include <cuda/std/functional>` and `#include <cub/block/block_reduce.cuh>` are
read, and no other `#include` is: they are blanked and the library classes they stand for are
declared in `PRELUDE` as models, so that clang reads `cub::BlockReduce<float, N>` and
`cuda::std::plus<>` by their canonical spelling, never by a name the text can pick. The headers
define macros that the text must not meet, so when either is included no identifier starting with
an underscore and a capital letter, no macro name of the headers' include closure
(`library_macros.NAMES`, frozen for CUB_VERSION 200802) and no `#define` is read; the plan asserts
that version (`Plan.assumes`), so NVRTC refuses to compile the text against another library. The
one call read is `BlockReduce(storage).Reduce(v, CubAddOp{}, count)` (`block_reduce`, see
`kernels._Kernel.reduce` for what is assumed of the library): anything else of CUB is refused.

Sizes from the target's model. libclang's nvptx64 layout and NVRTC's differ (`long double`: 8 bytes and 16), and
clang folds a `sizeof`, an `alignof`, an `alignas` into array bounds, template arguments and layouts before the
reader sees them. So, in every text: `sizeof` and `alignof` are read for `float`, `int` and `unsigned` written out
and for nothing else; `alignas` and `__align__` take a number, or numbers and those sizes; `long double`, a float
literal with the suffix `L`, `__int128`, `wchar_t` and `char8_t/16_t/32_t` are refused. `lemma verify` writes
`agreed.cu` (the text and `Plan.assumes`), which `benchmarks/production/run.py` compiles under NVRTC.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import library_macros, libclang_tree


class Reject(Exception):
    """The CUDA is outside the language the front-end can vouch for."""


# What a kernel may assume about CUDA. Declared for clang only: nothing here
# reaches the GPU, where NVRTC supplies the real thing.
PRELUDE = """\
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline
#define __inline__ inline
#define __align__(n) __attribute__((aligned(n)))
struct uint3 { unsigned int x, y, z; };
struct dim3 { unsigned int x, y, z; };
extern const __device__ uint3 threadIdx, blockIdx;
extern const __device__ dim3 blockDim, gridDim;
extern const __device__ int warpSize;
__device__ void __syncthreads();
__device__ float expf(float);
__device__ float logf(float);
__device__ float sqrtf(float);
__device__ float fabsf(float);
__device__ float fmaxf(float, float);
__device__ float fminf(float, float);
__device__ float fmaf(float, float, float);
__device__ float max(float, float);
__device__ float min(float, float);
__device__ int max(int, int);
__device__ int min(int, int);
__device__ float rsqrtf(float);
__device__ float __expf(float);
__device__ float __fdividef(float, float);
__device__ float __int_as_float(int);
__device__ float __shfl_xor_sync(unsigned int, float, int);
__device__ float __shfl_xor_sync(unsigned int, float, int, int);
__device__ float exp(float);
namespace std { using ::exp; template<class T> struct numeric_limits; template<> struct numeric_limits<float> { static __device__ float infinity(); static __device__ float quiet_NaN(); }; }
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };
typedef __fp16 __half;
typedef __half half;
typedef __bf16 __nv_bfloat16;
typedef __nv_bfloat16 nv_bfloat16;
__device__ float __half2float(__half);
__device__ __half __float2half(float);
__device__ __half __float2half_rn(float);
__device__ float __bfloat162float(__nv_bfloat16);
__device__ __nv_bfloat16 __float2bfloat16(float);
__device__ __nv_bfloat16 __float2bfloat16_rn(float);
__device__ __half __hadd(__half, __half);
__device__ __half __hsub(__half, __half);
__device__ __half __hmul(__half, __half);
__device__ __half __hdiv(__half, __half);
__device__ __half __hneg(__half);
__device__ __half __hfma(__half, __half, __half);
__device__ __half __hmax(__half, __half);
__device__ __half __hmin(__half, __half);
__device__ __half hexp(__half);
__device__ __half hlog(__half);
__device__ __half hsqrt(__half);
__device__ __nv_bfloat16 __hadd(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hsub(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hmul(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hdiv(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hneg(__nv_bfloat16);
__device__ __nv_bfloat16 __hfma(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hmax(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hmin(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 hexp(__nv_bfloat16);
__device__ __nv_bfloat16 hlog(__nv_bfloat16);
__device__ __nv_bfloat16 hsqrt(__nv_bfloat16);
struct __attribute__((aligned(8))) float2 { float x, y; };
struct __attribute__((aligned(16))) int4 { int x, y, z, w; };
__device__ float __ldg(const float*);
__device__ int __ldg(const int*);
__device__ float2 __ldg(const float2*);
__device__ int4 __ldg(const int4*);
namespace cuda { namespace std {
template <class T = void> struct plus {};
template <> struct plus<void> {};
} }
namespace cub {
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_RAKING, BLOCK_REDUCE_WARP_REDUCTIONS };
template <typename T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockReduce {
 public:
  struct TempStorage {};
  __device__ BlockReduce(TempStorage& temp_storage);
  template <typename ReductionOp> __device__ T Reduce(T input, ReductionOp reduction_op, int num_valid);
};
}
struct lemma_prelude_ends_here;
"""
# The floating types, by the names a kernel writes them with. Each holds a real number: the
# proof is about reals, so they are one type to the reader ("float"), and differ only in
# the memory a buffer of them takes (`ELEMENT`). clang is shown CUDA's half and bfloat16
# (from cuda_fp16.h and cuda_bf16.h, structs to NVRTC) as its own __fp16 and __bf16, two
# floating types of their own: a pointer to one is no pointer to another, so a buffer is
# never read as another type's bytes. NVRTC computes the same real operations on them,
# each rounded to the type's precision, which the proof does not look at.
FLOATS = {"float": "float", "double": "double", "__half": "half", "half": "half",
          "__nv_bfloat16": "bfloat16", "nv_bfloat16": "bfloat16"}
# Integer element types an index buffer may hold, by clang's spelling, with the largest number
# each holds. A load is read as an int (the narrow types are promoted to int by C++ before any
# arithmetic; `unsigned int`, `long` and the 64-bit types keep their own type on the nodes
# that use them, which `_SCALARS` gives its meaning: "long" or "uint"). A value of a narrow
# type is never declared, cast to or stored ("narrow" refuses it). `long` and `unsigned long`
# are 64 bits wide with NVRTC on Linux, which the launcher checks (`Unit.plain_long`).
INTEGERS = {"int": ("int", 2**31 - 1), "signed char": ("int8", 127), "unsigned char": ("uint8", 255),
            "short": ("int16", 2**15 - 1), "unsigned short": ("uint16", 2**16 - 1),
            "unsigned int": ("uint32", 2**32 - 1), "long long": ("int64", 2**63 - 1),
            "long": ("int64", 2**63 - 1), "unsigned long long": ("uint64", 2**64 - 1),
            "unsigned long": ("uint64", 2**64 - 1)}
# Conversions between floating types: the same real.
CONVERSIONS = ("__half2float", "__float2half", "__float2half_rn", "__bfloat162float", "__float2bfloat16",
               "__float2bfloat16_rn")
# Half and bfloat16 arithmetic, as the float function or operator it rounds.
HALF_MATH = {"__hadd": "+", "__hsub": "-", "__hmul": "*", "__hdiv": "/", "__hneg": "neg", "__hfma": "fmaf",
             "__hmax": "fmaxf", "__hmin": "fminf", "hexp": "expf", "hlog": "logf", "hsqrt": "sqrtf"}
# The headers that declare them. NVRTC includes them; the reader blanks the line out, since
# the prelude declares what it reads of them (`without_compiler_hints`).
HEADERS = ("cuda_fp16.h", "cuda_bf16.h", "cuda/std/limits")
# The two library headers a block reduction is written with. The prelude declares the one class and the one
# function object that the reader models of them (`_Reader.block_reduce`), and the reader blanks the lines like the
# others; NVRTC reads the libraries. Where either is included, no name of the text is a macro of theirs
# (`library_macros`).
LIBRARY_HEADERS = ("cuda/std/functional", "cub/block/block_reduce.cuh")
SENTINEL = "lemma_prelude_ends_here"
THREAD = ("threadIdx", "blockIdx", "blockDim", "gridDim")
BUILTINS = ("__syncthreads", "expf", "logf", "sqrtf", "rsqrtf", "fabsf", "fmaxf", "fminf", "fmaf", "__ldg", *CONVERSIONS,
            *HALF_MATH, "max", "min", "exp", "__expf", "__fdividef", "__int_as_float", "__shfl_xor_sync")
# CUDA's functions of floats that are read by `_Reader.cuda_math`.
CUDA_MATH = ("max", "min", "exp", "__expf", "__fdividef", "__int_as_float", "__shfl_xor_sync")
# CUDA's own vector types that are read as structs, as NVRTC has them built in (vector_types.h):
# float2 is two floats aligned to 8 bytes, int4 four ints aligned to 16. (float4 is read by the
# older rule of `_Reader.vector`.)
VECTORS = ("float2", "int4")
_CUDA_WORDS = {"__global__", "__device__", "__host__", "__shared__", "__forceinline__", "__inline__", "__syncthreads",
               "__align__",
               "__half", "__nv_bfloat16", "__ldg", "__expf", "__fdividef", "__int_as_float", "__shfl_xor_sync",
               *CONVERSIONS, *(f for f in HALF_MATH if f.startswith("__"))}
# "long" is `long` and `long long`, read as 64 bits wide (the module docstring says on what
# ground for `long`). "uint" is `unsigned int`, `unsigned long` and `unsigned long long`: the
# natural numbers up to INT_MAX, on which they agree. The lifter keeps every integer at or below
# INT_MAX in size whatever its type, and refuses what would wrap (`kernels._Kernel.difference`).
_SCALARS = {**{i: "narrow" for i in INTEGERS}, "int": "int", "unsigned int": "uint", "bool": "bool", "void": "void",
            "long": "long", "long long": "long", "unsigned long": "uint", "unsigned long long": "uint",
            **{f: "float" for f in FLOATS}}
# What a struct is made of, by clang's spelling: cells of four bytes each.
_LEAVES = {"float": "float", "int": "int", "unsigned int": "uint"}
_INTS = ("int", "uint", "long")


@dataclass(frozen=True, slots=True)
class Node:
    op: str
    type: str = ""          # the C type of a value; "" for statements
    value: object = None    # a literal, a variable, an operator, a callee, a field
    kids: tuple = ()

    def text(self, depth: int = 0) -> str:
        head = "  " * depth + self.op
        if self.value is not None:
            head += f" {self.value}"
        if self.type:
            head += f" : {self.type}"
        return "\n".join([head, *(k.text(depth + 1) if isinstance(k, Node) else "  " * (depth + 1) + repr(k)
                                  for k in self.kids)])


@dataclass(frozen=True, slots=True)
class Record:
    """A struct, as the cells it is made of. Every cell is four bytes, a float or an int, and
    the struct has no padding: cell k is at byte 4 * k, in the order of declaration."""
    name: str
    fields: tuple            # ((name, type, first cell), ...): "float", "int", "uint", "struct N", or "T[n]" of those
    cells: tuple             # each cell's type, in order: "float", "int" or "uint"
    align: int               # in bytes


@dataclass(frozen=True, slots=True)
class Unit:
    functions: dict          # name -> Node("function", ...), in source order
    launches: tuple          # (kernel, grid, block), in launch order: the numbers as written
    shapes: dict             # buffer -> declared layout as written, from `// lemma: shape NAME n n ...`
    sizes: dict              # name -> (input, axis), from `// lemma: size NAME INPUT AXIS`
    updates: dict            # output -> the input it is, updated in place, from `// lemma: update OUTPUT INPUT`
    # Several GPUs (docs/multi-gpu.md). ranks: ((mesh axis, count), ...) from `// lemma: ranks
    # AXIS N [AXIS N]`, empty on one GPU; splits: buffer -> (tensor axis, mesh axis) from
    # `// lemma: split NAME AXIS MESHAXIS`; rank_params: kernel parameter -> mesh axis from
    # `// lemma: rank NAME [MESHAXIS]`; peers: kernel parameter -> (buffer, {mesh axis: rank as
    # written}) from `// lemma: peer NAME BUFFER AXIS=EXPR ...`, or (buffer, mesh axis) for a
    # table of peer pointers from `// lemma: peers NAME BUFFER AXIS`.
    ranks: tuple = ()
    splits: dict = field(default_factory=dict)
    rank_params: dict = field(default_factory=dict)
    peers: dict = field(default_factory=dict)
    records: dict = field(default_factory=dict)      # struct name -> Record, CUDA's float2 and int4 among them
    # Whether a value of the text has the C type `long` or `unsigned long` (not `long long`), or
    # points to one, under any typedef. It is read as 64 bits wide, which NVRTC is made to confirm
    # (`kernels.Plan.assumes`): on Windows it is 32.
    plain_long: bool = False
    # The `__device__` functions that are called with an argument converted between integer types
    # (`threadIdx.x`, an unsigned, for an int parameter). NVRTC knows functions that clang was not shown, and
    # a hidden overload of the same name could take such an argument better than the function the reading
    # calls: the launcher has NVRTC confirm that the name is of one function (`kernels.Plan.assumes`).
    converted: frozenset = frozenset()
    templated: frozenset = frozenset()       # the functions that are instances of a function template


def available() -> bool:
    """Whether CUDA can be read: whether the libclang wheel loads."""
    return libclang_tree.available()


# -fnative-half-arguments-and-returns: half values may be passed to and returned from
# functions, as CUDA's __half may (clang otherwise allows __fp16 only behind a pointer).
_ARGS = ["-x", "cuda", "--cuda-device-only", "-nocudainc", "-nocudalib", "-std=c++14",
         "-Werror=implicit-function-declaration", "-Xclang", "-fnative-half-arguments-and-returns"]


# A number in a launch or shape line is written without spaces: digits, the name of a size,
# and + - * / with parentheses (`size_value`).
_NUMBER = r"[\w+\-*/()]+"
# A launch's grid or block: a number (a one-dimensional launch: only x is stated), or
# `dim3(x)`, `dim3(x, y)`, `dim3(x, y, z)` (the dimensions it writes are stated; `launch_dims`).
_DIM3 = rf"dim3\([ \t]*{_NUMBER}(?:[ \t]*,[ \t]*{_NUMBER}){{0,2}}[ \t]*\)"
_DIM = rf"(?:{_DIM3}|{_NUMBER})"
_LAUNCH = re.compile(rf"//[ \t]*lemma:[ \t]*launch[ \t]+(\w+)[ \t]+grid[ \t]+({_DIM})[ \t]+block[ \t]+({_DIM})[ \t]*$",
                     re.M)
_LAUNCH_ANY = re.compile(r"//[ \t]*lemma:[ \t]*launch\b")
_SHAPE = re.compile(rf"//[ \t]*lemma:[ \t]*shape[ \t]+([A-Za-z_]\w*)((?:[ \t]+{_NUMBER})+)[ \t]*$", re.M)
_SIZE = re.compile(r"//[ \t]*lemma:[ \t]*size[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]+(\d+)[ \t]*$", re.M)
_UPDATE = re.compile(r"//[ \t]*lemma:[ \t]*update[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
_RANKS = re.compile(r"//[ \t]*lemma:[ \t]*ranks((?:[ \t]+[A-Za-z_]\w*[ \t]+\d+)+)[ \t]*$", re.M)
_SPLIT = re.compile(r"//[ \t]*lemma:[ \t]*split[ \t]+([A-Za-z_]\w*)[ \t]+(\d+)[ \t]+([A-Za-z_]\w*)[ \t]*$", re.M)
_RANK = re.compile(r"//[ \t]*lemma:[ \t]*rank[ \t]+([A-Za-z_]\w*)(?:[ \t]+([A-Za-z_]\w*))?[ \t]*$", re.M)
_PEERS = re.compile(r"//[ \t]*lemma:[ \t]*peers[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)[ \t]*$",
                    re.M)
_PEER = re.compile(r"//[ \t]*lemma:[ \t]*peer[ \t]+([A-Za-z_]\w*)[ \t]+([A-Za-z_]\w*)"
                   r"((?:[ \t]+[A-Za-z_]\w*=[\w+*/%()]+)+)[ \t]*$", re.M)
_DIRECTIVE = re.compile(r"//[ \t]*lemma:[^\n]*$", re.M)


def launch_dims(text: str, sizes: dict[str, int], who: str) -> tuple[int, ...]:
    """The dimensions a launch line states for its grid or its block: `(n,)` for a number,
    `(x, y)` or `(x, y, z)` for `dim3(x, y[, z])` (each a number as `size_value` reads it, at
    least 1). A dimension the line does not write is not stated, and the kernel may not use it
    (`kernels._Lift.run`): `block 128` is a block of 128 threads in x, and a kernel that reads
    `threadIdx.y` of it is not the program the author launched with `dim3(32, 4)`."""
    m = re.fullmatch(r"dim3\((.*)\)", text)
    parts = [p.strip() for p in m[1].split(",")] if m else [text]
    dims = tuple(size_value(p, sizes, who) for p in parts)
    if not 1 <= len(dims) <= 3 or any(d < 1 for d in dims):
        raise Reject(f"{who}: `{text}` is not a launch dimension: one to three numbers, each at least 1")
    return dims


def size_value(text: str, sizes: dict[str, int], who: str) -> int:
    """The natural number a launch or shape line writes: digits, names of sizes, `+ - * /`
    and parentheses. `/` rounds down, and `-` may not go below zero."""
    tokens = re.findall(r"\d+|[A-Za-z_]\w*|[+\-*/()]", text)
    if "".join(tokens) != text:
        raise Reject(f"{who}: `{text}` is not a number")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom() -> int:
        t = peek()
        if t is None:
            raise Reject(f"{who}: `{text}` ends too early")
        take()
        if t == "(":
            v = total()
            if peek() != ")":
                raise Reject(f"{who}: `{text}` has an unclosed parenthesis")
            take()
            return v
        if t.isdigit():
            return int(t)
        if t in sizes:
            return sizes[t]
        raise Reject(f"{who}: `{t}` in `{text}` is not a number or a size declared with `// lemma: size`")

    def product() -> int:
        v = atom()
        while peek() in ("*", "/"):
            op, w = take(), atom()
            if op == "/" and w == 0:
                raise Reject(f"{who}: `{text}` divides by zero")
            v = v * w if op == "*" else v // w
        return v

    def total() -> int:
        v = product()
        while peek() in ("+", "-"):
            op, w = take(), product()
            v = v + w if op == "+" else v - w
            if v < 0:
                raise Reject(f"{who}: `{text}` goes below zero")
        return v

    value = total()
    if pos != len(tokens):
        raise Reject(f"{who}: `{text}` is not a number")
    return value
_DEFINE = re.compile(r"[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?![\w(])[^\n]*\Z")
# The words C++ keeps for itself. A translation unit may not `#define` one ([macro.names]),
# and the lines the launcher adds after the text (`gpu.agreed`) are written in them.
_KEYWORDS = frozenset("""alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t
    char32_t class compl const constexpr const_cast continue decltype default delete do double dynamic_cast else
    enum explicit export extern false final float for friend goto if inline int long mutable namespace new
    noexcept not not_eq nullptr operator or or_eq override private protected public register reinterpret_cast
    return short signed sizeof static static_assert static_cast struct switch template this thread_local throw
    true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq""".split())
# The namespace of those lines: the text has no name like it.
AGREE = "lemma_agree"


def macros(src: str) -> set[str]:
    """The names the text defines with `#define`."""
    found = (_DEFINE.match(line) for line in strip_comments(src).split("\n") if "#" in line)
    return {m[1] for m in found if m}


def screen(src: str, library: bool = False) -> None:
    """Refuse text that clang and NVRTC could read differently. `library`: it includes one of `LIBRARY_HEADERS`,
    whose macros NVRTC expands and clang does not see, so no name of the text may be one of them."""
    if not src.isascii():
        raise Reject("non-ASCII character")
    for bad, why in (("\\", "no backslashes (line continuations)"), ("??", "no trigraphs"),
                     ("%:", "no digraphs"), ("<%", "no digraphs"), ("%>", "no digraphs"),
                     ("<:", "no digraphs"), (":>", "no digraphs"), ("\r", "no carriage returns"),
                     ("\f", "no form feeds"), ("\v", "no vertical tabs"), ('"', "no string literals"),
                     ("'", "no character literals")):
        if bad in src:
            raise Reject(why)
    code = strip_comments(src)
    for line in code.split("\n"):
        if "#" in line:
            m = _DEFINE.match(line)
            if not m:
                raise Reject("the only preprocessor directive is an object-like `#define NAME value`")
            if library:
                raise Reject("a text that includes a library header (<cuda/std/functional>, <cub/block/block_reduce.cuh>) "
                             "has no `#define`: NVRTC would apply it to the library too")
            if (m[1].startswith("__") or m[1] in THREAD or m[1] in BUILTINS or m[1] in FLOATS
                    or m[1] in _KEYWORDS):
                raise Reject(f"`#define {m[1]}` redefines a reserved name")
    for word in re.findall(r"[A-Za-z_]\w*", code):
        if (word.startswith("__") and word not in _CUDA_WORDS) or word in ("asm", "defined", SENTINEL, AGREE):
            raise Reject(f"the name {word!r} is reserved")
        if library and (re.match(r"_[A-Z]", word) or word in library_macros.NAMES):
            raise Reject(f"the name {word!r} is a macro of the library headers the text includes")
    # What clang folds from its own model of the target before the reader sees it: sizeof, alignof, alignas,
    # an array bound written with them. libclang's nvptx64 layout and NVRTC's differ (long double is 8 bytes
    # to one and 16 to the other), so a size is read only for a type that is four bytes on both, written out.
    for m in re.finditer(r"\b(sizeof|alignof)\b(?!\s*\(\s*(float|int|unsigned|unsigned\s+int)\s*\))", code):
        raise Reject("sizeof and alignof are read for the type float, int or unsigned, written out, and for no other: "
                     "clang folds the size of any other type (or of a class of a library header) against its model of "
                     "the target, wherever it stands (an array bound, a template argument), and NVRTC against its own")
    for m in re.finditer(r"\b(alignas|__align__)\b\s*(?:\(([^()]*(?:\([^()]*\))?[^()]*)\))?", code):
        shown = re.sub(r"\b(?:sizeof|alignof)\s*\(\s*(?:float|int|unsigned|unsigned\s+int)\s*\)", "4", m[2] or "")
        if not re.fullmatch(r"[\d\s+*()-]*\d[\d\s+*()-]*", shown):
            raise Reject("alignas and __align__ take a number, or one made of numbers and the size of float, int or "
                         "unsigned written out: any other alignment is clang's model of the target, and NVRTC may differ")
    if re.search(r"\blong\s+double\b|\b(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?[lL]\b|\b__int128|\bwchar_t\b|\bchar(?:8|16|32)_t\b", code):
        raise Reject("long double, a float literal with the suffix L, __int128 and the wide character types are refused: "
                     "their sizes are not the same to clang's model of the target and to NVRTC")


def strip_comments(src: str) -> str:
    """Remove comments as C does, in one left-to-right scan."""
    out, pos = [], 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            pos = len(src) if end < 0 else end
            out.append(" ")
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            if end < 0:
                raise Reject("unterminated comment")
            pos = end + 2
            out.append(" ")
        else:
            out.append(src[pos])
            pos += 1
    return "".join(out)


@lru_cache(maxsize=64)
def _tree(src: str) -> dict:
    """clang's syntax tree of the candidate, in the shape of `clang -ast-dump=json`."""
    if not libclang_tree.available():
        raise Reject("libclang is not installed, and this CUDA needs it to be read")
    try:
        return libclang_tree.tree(src, PRELUDE, _ARGS)
    except libclang_tree.Unreadable as e:
        raise Reject(f"clang: {e}") from None


_PRAGMA_UNROLL = re.compile(r"[ \t]*#[ \t]*pragma[ \t]+unroll(?:[ \t]+[1-9][0-9]{0,3})?[ \t]*\Z")
_INCLUDE = re.compile(r"[ \t]*#[ \t]*include[ \t]*<(?:" + "|".join(re.escape(h) for h in (*HEADERS, *LIBRARY_HEADERS))
                      + r")>[ \t]*\Z")
_LIBRARY = re.compile(r"[ \t]*#[ \t]*include[ \t]*<(" + "|".join(re.escape(h) for h in LIBRARY_HEADERS) + r")>[ \t]*\Z")
# `namespace std { using namespace ::cuda::std; using ::exp; }`, on a line of its own: what NVRTC needs
# for `std::exp` and `std::numeric_limits<float>` after `#include <cuda/std/limits>`. The prelude declares
# the same two names in `std` (`exp` and `numeric_limits<float>::infinity` and `quiet_NaN`), so the reader
# blanks this one line out and reads `std::exp` as `::exp`, and no other name of `std` exists for it.
_STD_USING = re.compile(r"[ \t]*namespace[ \t]+std[ \t]*\{[ \t]*using[ \t]+namespace[ \t]+::cuda::std[ \t]*;"
                        r"[ \t]*using[ \t]+::exp[ \t]*;[ \t]*\}[ \t]*\Z")
# The head of a `__global__` kernel or of a `__device__` function, whatever its return type, its other
# specifiers (`inline`, `static`, `__forceinline__`, `__host__`, `__launch_bounds__(N)`) and the
# order they come in: the word, then anything that is no `;`, brace or parenthesis (at most 300
# characters of it, so that a text of nothing but `__device__` words is read in linear time; a
# longer head is left alone, and its `__restrict__` is refused), then the name and its
# parameters, which hold no parenthesis. The text stage only finds where a parameter list is;
# what a parameter is, is clang's to say (`_Reader.function`).
_HEAD = r"{}(?:[^;{{}}()]|__launch_bounds__\s*\([^()]*\)){{0,300}}?\b(?!__launch_bounds__\b)([A-Za-z_]\w*)\s*\(([^()]*)\)"
_KERNEL_HEAD = re.compile(_HEAD.format("__global__"))
_DEVICE_HEAD = re.compile(_HEAD.format("__device__"))
# One parameter written `T * __restrict__ name`: a single `*` right before the word (`const` may
# stand on either side of it), whatever `T` is spelled (`float`, `const long long`, `int64_t`,
# `cuda::std::int64_t`, `__half`, `float2`, a name a typedef gives; not a name a macro gives,
# `_restrict_spots` refuses that). Which type that is is not decided here: the text with the word
# blanked is read by clang, and the reader accepts the parameter only if clang calls it a pointer
# to a type the reader reads.
_RESTRICT_PARAM = re.compile(r"[A-Za-z_][\w:\s]*\*\s*(?:const\s+)?__restrict__(?:\s+const)?\s+([A-Za-z_]\w*)")


def _blank_comments(src: str) -> str:
    """`src` with every comment replaced by spaces, newlines kept: offsets stay the same."""
    out, pos = [], 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            end = len(src) if end < 0 else end
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            end = len(src) if end < 0 else end + 2
        else:
            out.append(src[pos])
            pos += 1
            continue
        out.append("".join(c if c == "\n" else " " for c in src[pos:end]))
        pos = end
    return "".join(out)


def _crossed_lines(src: str) -> set[int]:
    """The lines on which a comment spanning more than one line begins or ends."""
    out, pos = set(), 0
    while pos < len(src):
        if src.startswith("//", pos):
            end = src.find("\n", pos)
            pos = len(src) if end < 0 else end
        elif src.startswith("/*", pos):
            end = src.find("*/", pos + 2)
            end = len(src) if end < 0 else end + 2
            first, last = src.count("\n", 0, pos), src.count("\n", 0, end)
            if first != last:
                out.update((first, last))
            pos = end
        else:
            pos += 1
    return out


def _restrict_spots(code: str) -> list[tuple[int, str, str, str]]:
    """Every `__restrict__` on a pointer parameter of a kernel or of a `__device__` function
    head, as (offset in the text, "global" | "device", the function's name, the parameter's
    name). `code` is the text with its comments blanked. A parameter is `<anything> * [const]
    __restrict__ [const] name`: the type is not looked at here (spellings differ, `int64_t`
    and `long long` are one type), and `_Reader.function` accepts the parameter only if clang
    says it is a pointer to a type the reader reads.

    A head whose parameter list names a macro of the text (`#define b a, const float* b`
    turns `float* __restrict__ b` into `float* __restrict__ a, const float* b`, where NVRTC puts
    the word on `a`; a macro can as well add, drop or reorder the parameters) is refused when
    it carries the word: the text stage reads the parameters as written and could attribute
    the word to a parameter the compiler does not."""
    spots, defined = [], None
    for kind, head in (("global", _KERNEL_HEAD), ("device", _DEVICE_HEAD)):
        for m in head.finditer(code):
            start = m.start(2)
            found = len(spots)
            for param in m[2].split(","):
                p = (_RESTRICT_PARAM.fullmatch(param.strip())
                     if "__restrict__" in param and param.count("__restrict__") == 1 else None)
                if p:
                    spots.append((start + param.index("__restrict__"), kind, m[1], p[1]))
                start += len(param) + 1
            if len(spots) > found:
                defined = macros(code) if defined is None else defined
                named = [w for w in re.findall(r"[A-Za-z_]\w*", m[2]) if w in defined]
                if named:
                    raise Reject(f"`__restrict__` on a parameter of `{m[1]}`, whose parameter list names the macro "
                                 f"`{named[0]}`: a macro can change which parameter has the word, so it is refused; "
                                 "write the parameters out (a typedef gives a type a name)")
    return spots


def _restricts(src: str, kind: str) -> dict[str, tuple[str, ...]]:
    found: dict[str, list[str]] = {}
    for _, k, name, param in _restrict_spots(_blank_comments(src)):
        if k == kind:
            found.setdefault(name, []).append(param)
    return {name: tuple(params) for name, params in found.items()}


def device_restricts(src: str) -> dict[str, tuple[str, ...]]:
    """The pointer parameters of each `__device__` function that were written with
    `__restrict__` (and so are blanked out of the text the reader reads): function -> names.
    `kernels` holds each call to the promise (`_Kernel.inline`)."""
    return _restricts(src, "device")


def kernel_restricts(src: str) -> dict[str, tuple[str, ...]]:
    """The same for the parameters of each `__global__` kernel: kernel -> names."""
    return _restricts(src, "global")


def without_compiler_hints(src: str) -> str:
    """The text the reader reads: hints that change only how NVRTC compiles the CUDA, not
    what it computes, are blanked out with spaces. NVRTC still compiles the text as written.

    - A line that is only `#pragma unroll` or `#pragma unroll N`.
    - `__restrict__` on a pointer parameter of a `__global__` kernel, of any pointee type. It
      promises that no two parameters reach the same memory while one of them is written. Lemma
      launches every kernel on distinct buffers: inputs sit at disjoint places of one upload, and
      each output and scratch tensor has its own allocation. `kernel_restricts` records which
      parameters carry it.
    - `__restrict__` on a pointer parameter of a `__device__` function, of any pointee type and
      return type. There the caller picks the pointers, and NVRTC may move a load of the callee
      past a store if the promise is false, so the text is not read on faith: `device_restricts`
      records which parameters carry it, and the lifter refuses a call that gives the promise the
      lie (a buffer the call writes, reached through two of the parameters:
      `kernels._Kernel.inline`).

    Any other `#pragma` or `__restrict__` is left in place, and `screen` refuses it."""
    code = _blank_comments(src)
    lines = src.split("\n")
    crossed = _crossed_lines(src)
    for k, line in enumerate(code.split("\n")):
        # A comment that runs on to another line is one space to the preprocessor, so the
        # directive goes on past it: `#pragma unroll /*` + `*/ o[t] = 0.0f;` is one pragma
        # to NVRTC. Such a line is left as it is, and `screen` refuses it.
        if _PRAGMA_UNROLL.match(line) and k not in crossed:
            # Only the pragma itself: a comment on the line stays as written, so the reader
            # and NVRTC still agree on where every comment begins and ends.
            lines[k] = "".join(" " if a == b else a for a, b in zip(lines[k], line))
    src = "\n".join(lines)
    for at, *_ in _restrict_spots(code):
        src = src[:at] + " " * len("__restrict__") + src[at + len("__restrict__"):]
    lines = src.split("\n")
    for k, line in enumerate(code.split("\n")):
        # `#include <cuda_fp16.h>` and `<cuda_bf16.h>`, on a line of their own (comments
        # aside): NVRTC reads CUDA's header, the reader the declarations in PRELUDE.
        if (_INCLUDE.match(line) or _STD_USING.match(line)) and k not in crossed:
            lines[k] = "".join(" " if a == b else a for a, b in zip(lines[k], line))
    return "\n".join(lines)


_BOUNDS = re.compile(r"__launch_bounds__\s*\(")


def _bound_value(text: str) -> int:
    """The number a `__launch_bounds__` argument writes: int literals, + - *, comparisons
    and `a ? b : c`, with parentheses. Anything else is refused, and so is a literal with a
    leading zero: C++ reads `010` as octal 8."""
    tokens = re.findall(r"[0-9]+|<=|>=|<|>|==|!=|[-+*()?:]|\S", text)
    if "".join(tokens) != re.sub(r"\s+", "", text):
        raise Reject("__launch_bounds__ takes a constant of int literals")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom():
        t = take() if peek() else None
        if t == "(":
            v = ternary()
            if peek() != ")":
                raise Reject("__launch_bounds__: unbalanced parenthesis")
            take()
            return v
        if t and re.fullmatch(r"0|[1-9][0-9]*", t):
            return int(t)
        raise Reject("__launch_bounds__ takes a constant of decimal int literals")

    def term():
        v = atom()
        while peek() == "*":
            take()
            v *= atom()
        return v

    def total():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    def compare():
        v = total()
        if peek() in ("<=", ">=", "<", ">", "==", "!="):
            op, w = take(), total()
            v = int({"<=": v <= w, ">=": v >= w, "<": v < w, ">": v > w, "==": v == w, "!=": v != w}[op])
        return v

    def ternary():
        c = compare()
        if peek() != "?":
            return c
        take()
        a = ternary()
        if peek() != ":":
            raise Reject("__launch_bounds__: a `?` without its `:`")
        take()
        b = ternary()
        return a if c else b

    v = ternary()
    if pos != len(tokens):
        raise Reject("__launch_bounds__ takes a constant of int literals")
    return v


def launch_bounds(src: str) -> tuple[str, dict[str, int]]:
    """`src` with every `__launch_bounds__(N)` of a `__global__` function blanked out, and
    the bound N each such kernel names. `__launch_bounds__(N)` promises that the kernel is
    launched with at most N threads a block and makes the launch fail otherwise: it changes
    what the compiler may assume, never what a launch that runs computes. The reader keeps
    the number and refuses a launch of more threads (`parse`). Written
    `__global__ void __launch_bounds__(N) name(` or `__global__ __launch_bounds__(N) void name(`;
    one argument only (the second one asks for a minimum of blocks and is refused)."""
    code = _blank_comments(src)
    out, bounds = src, {}
    for m in _BOUNDS.finditer(code):
        depth, end = 1, m.end()
        while end < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[end], 0)
            end += 1
        if depth:
            raise Reject("__launch_bounds__: unbalanced parenthesis")
        arg = code[m.end():end - 1]
        before = code[:m.start()].rstrip()
        after = re.match(r"\s*(?:void\s+)?([A-Za-z_]\w*)\s*\(", code[end:])
        if not (before.endswith("__global__ void") or before.endswith("__global__")
                or re.search(r"__global__\s+void$", before) or re.search(r"__global__$", before)) or not after:
            raise Reject("__launch_bounds__ is read only in `__global__ void __launch_bounds__(N) name(`")
        value = _bound_value(arg)
        if value < 1 or value > 1024 or after[1] in bounds:
            raise Reject("__launch_bounds__: a bound from 1 to 1024, once for a kernel")
        bounds[after[1]] = value
        out = out[:m.start()] + "".join(c if c == "\n" else " " for c in out[m.start():end]) + out[end:]
    return out, bounds


def libraries(src: str) -> frozenset:
    """The library headers that the text includes, on a line of their own (comments aside)."""
    crossed = _crossed_lines(src)
    found = (_LIBRARY.match(line) for k, line in enumerate(_blank_comments(src).split("\n")) if k not in crossed)
    return frozenset(m[1] for m in found if m)


def parse(src: str) -> Unit:
    restricts, kernel = device_restricts(src), kernel_restricts(src)
    included = libraries(src)
    src = without_compiler_hints(src)
    src, bounds = launch_bounds(src)
    screen(src, bool(included))
    unit = _Reader(src, restricts, kernel, included).unit()
    # The bounds were read from the text as written, before clang saw it. Each must sit on a
    # kernel clang read under that very name: a name the preprocessor rewrites (`#define NAME k`)
    # would leave the bound of `k` unchecked.
    defined = macros(src)
    for kind, names in (("device", restricts), ("global", kernel)):
        for name in names:
            function = unit.functions.get(name)
            if function is None or function.value[0] != kind or name in defined:
                raise Reject(f"`__restrict__` on the parameters of `{name}`, which is not the name of a "
                             f"`__{kind}__` function as written")
    for name in bounds:
        function = unit.functions.get(name)
        if function is None or function.value[0] != "global" or name in defined:
            raise Reject(f"__launch_bounds__ before `{name}`, which is not the name of a `__global__` kernel as written")
    # A launch of more threads than the bound is stopped by the GPU with an error and computes
    # nothing; the reader refuses it too, so a text is proved only for launches that run.
    for kernel, _, block in unit.launches:
        if kernel in bounds:
            try:
                width = math.prod(launch_dims(block, {}, f"launch of {kernel}"))
            except Reject:
                width = None
            if width is None or width > bounds[kernel]:
                raise Reject(f"launch of {kernel}: block {block} is more threads than its __launch_bounds__({bounds[kernel]})")
    return unit


def _ctype(qual: str, who: str) -> str:
    """One of the value types, from clang's spelling of a C type."""
    q = " ".join(qual.split())
    # On several GPUs, a table of peer pointers (docs/multi-gpu.md): `const float* const* parts`
    m = re.fullmatch(r"const (\w+(?: \w+)*) \*const \*(?:const)?", q)
    if m and m[1] in FLOATS:
        return "const float**"
    m = re.fullmatch(r"(const )?(\w+(?: \w+)*) \*(?:const)?", q)
    if m and m[2] == "bool":
        return ("const " if m[1] else "") + "bool*"           # only a local that starts as nullptr (`decl`)
    if m and (m[2] in INTEGERS or m[2] in FLOATS):
        return ("const " if m[1] else "") + ("int" if m[2] in INTEGERS else "float") + "*"
    m = re.fullmatch(r"(?:const )?(\w+)\[(\d+)\]", q)
    if m and m[1] in FLOATS:
        return f"float[{int(m[2])}]"
    m = re.fullmatch(r"(\w+)\[(\d+)\]\[(\d+)\]", q)
    if m and m[1] in FLOATS:
        return f"float[{int(m[2]) * int(m[3])}]"           # a two-dimensional array is its rows one after the other
    q = q.removeprefix("const ")
    if q in _SCALARS:
        return _SCALARS[q]
    raise Reject(f"{who}: unsupported type `{qual}`")


def element(qual: str) -> str:
    """The type of the elements a pointer parameter points to, as stored: "float", "half",
    "bfloat16", "double", "int", or an integer type of another width ("int8", "uint16", ...)."""
    q = " ".join(qual.split()).removeprefix("const ")
    name = q.split(" *", 1)[0].strip()
    return INTEGERS[name][0] if name in INTEGERS else FLOATS[name]


def top(element_type: str) -> int | None:
    """The largest number an integer element type holds (None for a floating type)."""
    return next((t for e, t in INTEGERS.values() if e == element_type), None)


class _Reader:
    def __init__(self, src: str, restricts: dict | None = None, kernel_restricts: dict | None = None,
                 libraries: frozenset = frozenset()):
        self.src = src
        self.libraries = libraries            # the library headers the text includes (`LIBRARY_HEADERS`)
        self.restricts = restricts or {}      # `__device__` function -> its parameters written with `__restrict__`
        self.kernel_restricts = kernel_restricts or {}      # the same for each `__global__` kernel
        self.who = "candidate"
        self.vars: dict[str, str] = {}       # clang declaration id -> our variable name
        self.used: set[str] = set()
        self.thread: dict[str, str] = {}     # declaration id -> threadIdx, blockIdx, ...
        self.builtin: dict[str, str] = {}    # declaration id -> built-in function
        self.user: dict[str, str] = {}       # declaration id -> user function
        self.functors: dict[str, str] = {}   # a functor struct's name -> the function that is its `operator()`
        self.functor_vars: dict[str, str] = {}   # declaration id of a local of such a struct -> that struct's name
        self.limits: dict[str, str] = {}     # declaration id -> "infinity" or "quiet_NaN" (std::numeric_limits<float>)
        self.vectors: dict[str, str] = {}    # declaration id of a float4 -> our name for it
        self.inputs: set[str] = set()        # the current kernel's `const float*` parameters, by our name
        self.records: dict[str, Record] = {} # struct name -> its cells
        self.types: dict[str, str] = {}      # a typedef or `using` name -> the type it names, as clang spells it
        self.plain_long = False              # whether a value has the C type `long` (`Unit.plain_long`)
        self.constants: dict[str, int] = {}  # declaration id of a struct's static constexpr int -> its value
        self.functions: dict[str, Node] = {} # the functions read so far
        self.defaults: dict[str, tuple] = {} # function -> the constant each parameter's default argument is (None: none)
        self.signatures: dict[str, tuple] = {}   # function -> its parameters, known before its body is read
        self.alone: dict | None = None       # the call that is a statement of its own, while it is read
        self.templated: set[str] = set()     # ... and the ones that are instances of a function template
        self.closure_instances: set[str] = set()   # ... of those, the ones that take a closure
        self.converted: set[str] = set()     # the functions called with an argument converted between integer types
        self.class_aliases: dict[str, str] = {}   # a `using` name -> the library class it names (`class_alias`)
        self.storages: dict[str, tuple] = {}      # declaration id of a block reduction's TempStorage -> (our name, N)
        self.cells: set[str] = set()          # declaration ids of the float locals that a lambda captures by reference
        self.lambdas: dict[str, tuple] = {}   # "L:C" of a lambda expression -> (its function's name, ((capture, type), ...))
        self.closures: dict[str, tuple] = {}  # declaration id of a closure variable or parameter -> (function, capture arguments)
        self.instances: dict[tuple, str] = {} # (usr, type) of an instance of a function template -> its function's name
        self.templates: set[str] = set()      # the names of the function templates
        self.in_instance = False              # whether the function being read is an instance of a function template
        self.shared_scalars: set[str] = set()    # declaration ids of `__shared__ float s;`, read as `float s[1]`
        self.addresses: set[str] = set()     # the locals of the function being read that hold an address (type "addr")
        self.reserved: set[str] = set()      # every name the prelude declares
        self.macros = macros(src)            # every name the text defines with `#define`
        self.accessors: dict[str, tuple] = {}    # class name -> (its base's name or None, the pointer field's type, ints)
        self.accessor_ids: dict[str, str] = {}   # clang declaration id of such a class -> its name
        self.getters: dict[str, str] = {}        # clang declaration id of a `T* data()` method -> the pointer type it returns
        self.holders: dict[str, str] = {}        # declaration id of a kernel parameter of such a class -> our name for it

    def fail(self, why: str):
        raise Reject(f"{self.who}: {why}")

    def unit(self) -> Unit:
        top = _tree(self.src)
        if top.get("kind") != "TranslationUnitDecl":
            self.fail("unexpected syntax tree")
        decls, prelude = [], True
        for d in top.get("inner", []):
            if d.get("isImplicit"):
                continue
            if prelude:
                self.reserved.add(d.get("name", ""))
                if d.get("kind") == "VarDecl" and d.get("name") in THREAD:
                    self.thread[d["id"]] = d["name"]
                elif d.get("kind") == "VarDecl" and d.get("name") == "warpSize":
                    self.constants[d["id"]] = 32            # every NVIDIA GPU so far has warps of 32 threads
                elif d.get("kind") == "FunctionDecl" and d.get("name") in BUILTINS:
                    self.builtin[d["id"]] = d["name"]
                elif d.get("kind") == "CXXRecordDecl" and d.get("name") in VECTORS:
                    self.record(d)
                elif d.get("name") == "std":
                    # the prelude's `std::numeric_limits<float>`: its two static methods
                    for k in d.get("inner", []):
                        # (libclang_tree names the class; the clang program's dump has the specialization, whose
                        # first child is its template argument)
                        if k.get("name") == "numeric_limits" and (
                                (k.get("kind") == "CXXRecordDecl"
                                 and k.get("type", {}).get("qualType") == "std::numeric_limits<float>")
                                or (k.get("kind") == "ClassTemplateSpecializationDecl" and any(
                                    a.get("kind") == "TemplateArgument" and a.get("type", {}).get("qualType") == "float"
                                    for a in k.get("inner", [])))):
                            self.limits.update({m["id"]: m["name"] for m in k.get("inner", [])
                                                if m.get("kind") == "CXXMethodDecl"})
                if d.get("name") == SENTINEL:
                    prelude = False
                continue
            decls.append(d)
        if prelude:
            self.fail("the prelude was not read")
        functions = self.functions
        for d in decls:
            self.who = "candidate"
            if d.get("kind") in ("TypedefDecl", "TypeAliasDecl"):
                self.alias(d)
                continue
            if d.get("kind") == "FunctionTemplateDecl":
                # Never read as written: a call of it is read as the instance clang made for that call
                # (`instance`), with the types filled in, which is the function that runs.
                if d["name"] in functions or d["name"] in self.templates or d["name"] in BUILTINS \
                        or d["name"] in THREAD or d["name"] in self.records or d["name"] in self.types \
                        or d["name"] in self.reserved:
                    self.fail(f"{d['name']} is defined twice or redefines a built-in")
                self.templates.add(d["name"])
                continue
            if d.get("kind") == "CXXRecordDecl":
                if d.get("tagUsed") == "class" or d.get("bases"):
                    self.accessor(d)
                elif d.get("tagUsed") == "struct" and any(
                        k.get("kind") == "CXXMethodDecl" and k.get("name") == "operator()" and not k.get("isImplicit")
                        for k in d.get("inner", [])):
                    # (a struct that uses its copy leaves an implicit `operator=` in the program's dump)
                    self.functor(d)
                else:
                    self.record(d)
                continue
            if d.get("kind") != "FunctionDecl" or not any(k.get("kind") == "CompoundStmt" for k in d.get("inner", [])):
                self.fail("only function definitions, struct definitions and names for types may appear at the "
                          f"top level, found {d.get('kind')} {d.get('name', '')}".rstrip())
            name = d["name"]
            if (name in functions or name in BUILTINS or name in THREAD or name in self.records or name in self.types
                    or name in self.reserved or name in self.templates):
                self.fail(f"{name} is defined twice or redefines a built-in")
            self.user[d["id"]] = name
            functions[name] = self.function(d)
        self.who = "candidate"
        launches = tuple((m[1], m[2], m[3]) for m in _LAUNCH.finditer(self.src))
        shapes = {m[1]: tuple(m[2].split()) for m in _SHAPE.finditer(self.src)}
        sizes = {}
        for m in _SIZE.finditer(self.src):
            if m[1] in sizes or m[1] in functions or m[1] in THREAD or m[1] in BUILTINS:
                self.fail(f"the size {m[1]} is declared twice or takes a name that is in use")
            sizes[m[1]] = (m[2], int(m[3]))
        # A line that begins as one of ours and is none of them would be ignored, and the text
        # would then run with fewer launches or another layout than its author wrote.
        updates = {}
        for m in _UPDATE.finditer(self.src):
            if m[1] in updates or m[2] in updates.values():
                self.fail(f"`{m[0].strip()}`: {m[1]} or {m[2]} is already in an update line")
            updates[m[1]] = m[2]
        ranks, splits, rank_params, peers = self.several_gpus()
        known = {m.start() for pattern in (_LAUNCH, _SHAPE, _SIZE, _UPDATE, _RANKS, _SPLIT, _RANK, _PEER, _PEERS)
                 for m in pattern.finditer(self.src)}
        for m in _DIRECTIVE.finditer(self.src):
            if m.start() not in known:
                self.fail(f"`{m[0].strip()}` is not a launch, shape, size or update line (nor, on several GPUs, "
                          "a ranks, split, rank, peer or peers line)")
        return Unit(functions, launches, shapes, sizes, updates, ranks, splits, rank_params, peers,
                    dict(self.records), self.plain_long, frozenset(self.converted), frozenset(self.templated))

    # -- types ---------------------------------------------------------------

    def resolve(self, qual: str) -> str:
        """clang's spelling of a type with every name a typedef or `using` gave replaced by the
        type it names. Such a name stands for a plain type (`alias`), so replacing the word
        is replacing the type."""
        return re.sub(r"[A-Za-z_]\w*", lambda m: self.types.get(m[0], m[0]), qual)

    def ctype(self, qual: str) -> str:
        """One of the value types. A struct S is "struct S"; a pointer to one "struct S*" or
        "const struct S*"; a reference to one, on a parameter, "struct S&" or "const struct
        S&"; an array of them inside a struct "struct S[n]"."""
        q = " ".join(self.resolve(qual).split())
        if re.search(r"\blong\b", q.replace("long long", "")):
            self.plain_long = True      # C's `long`: 64 bits wide with NVRTC on Linux, 32 on Windows
        m = re.fullmatch(r"(const )?(\w+)( \*(?:const)?| &|\[\d+\])?", q)
        if m and m[2] in self.records:
            const, tail = m[1] or "", m[3] or ""
            if tail.startswith(" *"):
                return f"{const}struct {m[2]}*"
            if tail == " &":
                return f"{const}struct {m[2]}&"
            return f"struct {m[2]}{tail}"
        return _ctype(q, self.who)

    def alias(self, d: dict):
        """`typedef long long int64_t;` or `using vec = PackedVec;`: a second name for a scalar
        type or a struct. The name means that one type wherever the text uses it, inside the
        function that declares it or outside: it is declared once (or again as the same
        type), and it is the name of nothing else, not of a type of CUDA's (`dim3`), of a
        function or of a macro. `resolve` replaces the word by the type on that ground."""
        name = d.get("name", "")
        if self.class_alias(d):
            return
        target = " ".join(self.resolve(d["type"]["qualType"]).split())
        if target not in self.records and (target not in _SCALARS or target == "void"):
            self.fail(f"`{name}` names the type `{d['type']['qualType']}`; a typedef or `using` names a scalar "
                      "type or a struct, not a pointer, an array or a const type")
        if (self.types.get(name, target) != target or name in self.records or name in _SCALARS or name == "float4"
                or name in THREAD or name in BUILTINS or name in self.functions or name in self.reserved
                or name in self.macros):
            self.fail(f"the type name {name} is declared twice or takes a name that is in use")
        self.types[name] = target

    def class_alias(self, d: dict) -> bool:
        """`using BlockReduce = cub::BlockReduce<float, 1024>;` and `using CubAddOp = cuda::std::plus<>;`: a name
        for the one class of a library header that the reader models (`block_reduce`), with the header included.
        The class is the prelude's, by the spelling clang gives its type; the name is of nothing else."""
        canonical = d.get("canonical", "")
        if canonical == "cuda::std::plus<void>":
            header = "cuda/std/functional"
        elif re.fullmatch(r"cub::BlockReduce<float, \d+>", canonical):
            header = "cub/block/block_reduce.cuh"
        else:
            return False
        name = d.get("name", "")
        if (header not in self.libraries or self.class_aliases.get(name, canonical) != canonical or name in self.records
                or name in _SCALARS or name in self.types or name in THREAD or name in BUILTINS or name in self.functions
                or name in self.reserved or name in self.macros or name in self.templates):
            self.fail(f"`{name}` names {canonical}: the text includes <{header}>, and the name is declared once and is "
                      "of nothing else")
        self.class_aliases[name] = canonical
        return True

    def temp_storage(self, d: dict, attrs: list, inits: list, n: int) -> Node:
        """`__shared__ typename BlockReduce::TempStorage storage;`: the storage of the one block reduction that uses it."""
        if ("cub/block/block_reduce.cuh" not in self.libraries or [k["kind"] for k in attrs] != ["CUDASharedAttr"]
                or d.get("constexpr") or [k.get("kind") for k in inits] != ["CXXConstructExpr"] or inits[0].get("inner")):
            self.fail(f"{d['name']}: the storage of a block reduction is `__shared__ typename BlockReduce::TempStorage "
                      "name;`, with <cub/block/block_reduce.cuh> included")
        name = self.fresh(d["name"])
        self.storages[d["id"]] = (name, n)
        return Node("decl", "tempstorage", (name, True, n), ())

    def block_reduce(self, e: dict) -> Node:
        """`BlockReduce(storage).Reduce(v, CubAddOp{}, n)`: the sum of v over the lanes of the block, in thread 0
        (`kernels._Kernel.reduce` says what the library does and what is assumed of it). It is recognised by the
        method the prelude declares of the class, by clang's own spelling of the class and of the operator's type,
        and not by the names the text gives them. No other method, operator or form of the call is read."""
        ref, kids = e.get("referencedDecl", {}), e.get("inner", [])
        m = re.fullmatch(r"cub::BlockReduce<float, (\d+)>", ref.get("parent", ""))
        why = ("a block reduction is `BlockReduce(storage).Reduce(v, CubAddOp{}, n)` for the `__shared__` storage of "
               "cub::BlockReduce<float, N>, with <cub/block/block_reduce.cuh> and <cuda/std/functional> included, v a "
               "float, CubAddOp cuda::std::plus<> and n an int")
        if self.unsure:
            self.fail("a block reduction is not an arm of ?:, a side of && or ||, or part of a loop's header")
        if (ref.get("name") != "Reduce" or "/prelude.h:" not in ref.get("id", "") or not m or len(kids) != 4
                or self.libraries != frozenset(LIBRARY_HEADERS) or kids[0].get("kind") != "MemberExpr"
                or kids[0].get("isArrow") or len(kids[0].get("inner", [])) != 1):
            self.fail(why)
        obj = kids[0]["inner"][0]
        while obj.get("kind") in ("ImplicitCastExpr", "CXXFunctionalCastExpr", "CXXConstructExpr", "ParenExpr") and len(
                obj.get("inner", [])) == 1:
            obj = obj["inner"][0]
        stored = self.storages.get(obj.get("referencedDecl", {}).get("id")) if obj.get("kind") == "DeclRefExpr" else None
        if stored is None or stored[1] != int(m[1]):
            self.fail(why)
        op = kids[2]
        while op.get("kind") in ("ImplicitCastExpr", "CXXFunctionalCastExpr", "CXXConstructExpr", "ParenExpr") and len(
                op.get("inner", [])) == 1:
            op = op["inner"][0]
        shapes = (op.get("kind") == "InitListExpr" and not op.get("inner"))
        if not shapes or op.get("type", {}).get("canonical") != "cuda::std::plus<void>":
            self.fail(why)
        value, count = self.value(kids[1]), self.value(kids[3])
        if value.type != "float" or count.type not in _INTS:
            self.fail(why)
        return Node("reduce", "float", (int(m[1]),), (Node("var", "tempstorage", stored[0]), value, count))

    def record(self, d: dict):
        """A struct of floats and ints: `struct alignas(16) Vec { static constexpr int N = 2;
        float2 elts[N]; };`. Its fields are float, int, unsigned, structs read earlier, and
        arrays of those; it may hold static constexpr int members, which are constants.
        Nothing else: no functions, constructors, bases, bit-fields or initializers, so
        copying one copies its fields and nothing a user wrote runs.

        Every cell is four bytes and the struct must have no padding: each field starts
        where the one before ended, and the last ends at a multiple of the alignment. C++
        lays the fields out in the order of declaration, so with no padding there is one
        layout, the same for clang and for NVRTC: cell k at byte 4 * k."""
        name = d.get("name", "")
        if d.get("tagUsed") != "struct" or not d.get("completeDefinition") or not name or d.get("bases"):
            self.fail(f"unsupported declaration of {name or 'a type'}: a struct is defined whole, with a name "
                      "and without base classes")
        if name in self.records or name in self.types or name in self.functions:
            self.fail(f"{name} is defined twice")
        if name in self.macros or (name in self.reserved and name not in VECTORS):
            # (the launcher's `sizeof(NAME)` after the text must mean this struct to NVRTC)
            self.fail(f"struct {name} takes the name of a macro or of something CUDA declares")
        data = d.get("definitionData", {})
        if not data.get("isPOD") or data.get("hasMutableFields"):
            # clang's own word on the definition as a whole. A struct that is no POD runs
            # something when it is built or copied (a member with an initializer has a
            # constructor that sets it); a `mutable` field is written through a const
            # reference. Both are also refused field by field below.
            self.fail(f"struct {name}: a struct holds plain fields and static constexpr int members, without "
                      "initializers and without `mutable`")
        fields, cells, align = [], [], 4
        for k in d.get("inner", []):
            if k.get("isImplicit"):
                continue                    # itself, and the copies C++ declares for it
            kind = k.get("kind")
            if kind == "AlignedAttr":
                # The JSON holds the number; the library only the struct's alignment as a whole.
                given = [c["value"] for c in k.get("inner", []) if c.get("kind") == "ConstantExpr" and "value" in c]
                wanted = int(given[0]) if given else d.get("align")
                if not isinstance(wanted, int) or wanted < 1:
                    self.fail(f"struct {name}: unsupported alignment")
                align = max(align, wanted)
            elif kind == "VarDecl":
                self.constant(name, k)
            elif kind == "FieldDecl" and not (k.get("isBitfield") or k.get("hasInClassInitializer") or k.get("inner")
                                              or k.get("mutable")):
                q = " ".join(self.resolve(k["type"]["qualType"]).split())
                m = re.fullmatch(r"(\w+(?: \w+)*?)(?:\[(\d+)\])?", q)
                base = m and (_LEAVES.get(m[1]) or (f"struct {m[1]}" if m[1] in self.records else None))
                if not base or (m[2] is not None and int(m[2]) < 1):
                    self.fail(f"struct {name}: field {k.get('name')} has type `{k['type']['qualType']}`; a field is "
                              "a float, an int, an unsigned, a struct, or an array of those")
                inner = self.records[base[7:]] if base.startswith("struct ") else None
                each = inner.cells if inner else (base,)
                need = inner.align if inner else 4
                if (4 * len(cells)) % need:
                    self.fail(f"struct {name}: padding before field {k.get('name')}")
                if any(k.get("name") == f for f, _, _ in fields):
                    self.fail(f"struct {name}: two fields named {k.get('name')}")
                fields.append((k.get("name"), base if m[2] is None else f"{base}[{int(m[2])}]", len(cells)))
                cells.extend(each * (1 if m[2] is None else int(m[2])))
                align = max(align, need)
            else:
                self.fail(f"struct {name}: a struct holds plain fields and static constexpr int members, "
                          f"found {kind} {k.get('name', '')}".rstrip())
        if not cells or (4 * len(cells)) % align or align & (align - 1):
            self.fail(f"struct {name}: it is empty, or has padding at its end")
        if "size" in d and (d.get("size"), d.get("align")) != (4 * len(cells), align):
            self.fail(f"struct {name}: clang lays it out in {d.get('size')} bytes aligned to {d.get('align')}, "
                      f"not in {4 * len(cells)} aligned to {align}")
        self.records[name] = Record(name, tuple(fields), tuple(cells), align)

    def functor(self, d: dict):
        """`struct Add { __device__ float operator()(float a, float b) const { return a + b; } };`: a function
        object, a struct with no data (no field, no constant, no base class) and one `operator()`, which is a
        `__device__` function of its own. A local `Add r;` holds nothing, and `r(x, y)` runs that function with
        the arguments, so the object is dropped and the call is read as a call of a function named
        `Add::operator()` (the functions are inlined, `kernels._Kernel.inline`)."""
        name = d.get("name", "")
        if (d.get("tagUsed") != "struct" or not d.get("completeDefinition") or not name or d.get("bases")
                or not d.get("definitionData", {}).get("isPOD")):
            self.fail(f"unsupported declaration of {name or 'a type'}: a function object is a struct that is defined "
                      "whole, with a name, without base classes")
        if (name in self.records or name in self.types or name in self.functions or name in self.functors
                or name in self.macros or name in self.reserved or name in BUILTINS or name in THREAD):
            self.fail(f"{name} is defined twice or takes the name of a macro or of something CUDA declares")
        methods = []
        for k in d.get("inner", []):
            if k.get("isImplicit"):
                continue
            if k.get("kind") != "CXXMethodDecl" or k.get("name") != "operator()":
                self.fail(f"struct {name}: a function object holds `operator()` and nothing else, found "
                          f"{k.get('kind')} {k.get('name', '')}".rstrip())
            # (libclang_tree says `isStatic` and `isVirtual`; the clang program's dump says `storageClass` and
            # `virtual`, and has no access of a member: a `private:` is an AccessSpecDecl, which is refused above)
            if (k.get("isStatic") or k.get("storageClass") == "static" or k.get("isVirtual") or k.get("virtual")):
                self.fail(f"struct {name}: operator() is a method that is neither static nor virtual")
            methods.append(k)
        if len(methods) != 1:
            self.fail(f"struct {name}: a function object has exactly one operator()")
        method = methods[0]
        function = f"{name}::operator()"
        self.user[method["id"]] = function
        self.functors[name] = function
        self.who = function
        self.functions[function] = self.function({**method, "name": function})

    def accessor(self, d: dict):
        """A tensor accessor, the class a framework passes a kernel by value to name a buffer:

            class Base { public: using PtrType = const float*;
                __host__ __device__ PtrType data() const { return data_; }
                __host__ __device__ int size(int i) const { return sizes_[i]; }
              protected: PtrType data_; int sizes_[4]; int strides_[4]; };
            class Acc : public Base { public: using PtrType = const float*; };

        It is the class of a kernel parameter, nothing else is read of it. The class holds one
        pointer to float or int first, then arrays of int, and nothing else: the root base has
        those fields, a derived class adds none and derives publicly, with no virtual method
        and no constructor, so its layout is the pointer at byte 0 and the ints after it,
        `size` bytes (checked against clang's own layout). The only member the kernel may use
        is a method whose body is `return <the pointer field>;`: `input.data()` is then the
        parameter's buffer. `size()`, `stride()` and the fields are not read (a kernel that
        uses them is refused where it does). The struct to pass is the buffer's address, then
        the sizes and the strides of the tensor in elements; the launcher does not build it
        yet and refuses such a launch."""
        name = d.get("name", "")
        why = f"class {name}"
        if (not d.get("completeDefinition") or not name or name in self.records or name in self.types
                or name in self.accessors or name in self.functions or name in self.macros or name in self.reserved
                or name in _SCALARS or name in THREAD):
            self.fail(f"{why}: a class is defined whole, with a name nothing else has")
        data = d.get("definitionData", {})
        if not data.get("isPOD") or data.get("hasMutableFields"):
            self.fail(f"{why}: a tensor accessor is a plain class (no virtual method, no constructor or "
                      "initializer of its own)")
        bases = d.get("bases", [])
        base = None
        if bases:
            if len(bases) != 1 or bases[0].get("access") != "public" or bases[0].get("id") not in self.accessor_ids:
                self.fail(f"{why}: it derives publicly from one tensor accessor class defined before it")
            base = self.accessor_ids[bases[0]["id"]]
        fields, methods = [], []
        for k in d.get("inner", []):
            kind = k.get("kind")
            if kind in ("AccessSpecDecl", "CXXBaseSpecifier", "TypeAliasDecl", "TypedefDecl"):
                continue
            if kind == "FieldDecl" and not (k.get("isBitfield") or k.get("hasInClassInitializer") or k.get("inner")
                                            or k.get("mutable")):
                fields.append((k.get("name"), " ".join(k.get("canonical", "").split())))
            elif kind == "CXXMethodDecl" and not k.get("isStatic") and not k.get("isVirtual"):
                methods.append(k)
            else:
                self.fail(f"{why}: only fields, methods and names for types, found {kind} {k.get('name', '')}".rstrip())
        if base is not None:
            if fields:
                self.fail(f"{why}: a derived accessor class has no fields of its own")
            ptr, ints = self.accessors[base][1], self.accessors[base][2]
            fields = None
        else:
            if not fields or not re.fullmatch(r"(?:const )?(?:float|int) \*", fields[0][1]):
                self.fail(f"{why}: its first field is a pointer to float or to int")
            ptr, ints = fields[0][1], 0
            for fname, ftype in fields[1:]:
                m = re.fullmatch(r"(?:const )?int\[(\d+)\]", ftype)
                if not m or int(m[1]) < 1:
                    self.fail(f"{why}: after the pointer, fields are arrays of int, not {fname}: `{ftype}`")
                ints += int(m[1])
            if len({f for f, _ in fields}) != len(fields):
                self.fail(f"{why}: two fields of one name")
        size = (8 + 4 * ints + 7) // 8 * 8
        if d.get("size") != size or d.get("align") != 8:
            self.fail(f"{why}: clang lays it out in {d.get('size')} bytes aligned to {d.get('align')}, not {size} "
                      "aligned to 8 (a pointer, then its ints)")
        for m in methods:
            # `return data_;` is a read of the pointer: the one thing a kernel may call
            body = [c for c in m.get("inner", []) if c.get("kind") == "CompoundStmt"]
            if body and len(body[0].get("inner", [])) == 1 and body[0]["inner"][0].get("kind") == "ReturnStmt":
                e = body[0]["inner"][0].get("inner", [{}])[0] if body[0]["inner"][0].get("inner") else {}
                while e.get("kind") in ("ImplicitCastExpr", "ParenExpr") and len(e.get("inner", [])) == 1:
                    e = e["inner"][0]
                result = re.sub(r"\s*\bconst$|\*const$", lambda x: "*" if x[0].endswith("*const") else "",
                                " ".join(m.get("result", "").split()))
                if (e.get("kind") == "MemberExpr" and not e.get("inner") and not e.get("isArrow")
                        and e.get("name") == (self.fields_of(base)[0][0] if base else fields[0][0])
                        and not any(c.get("kind") == "ParmVarDecl" for c in m["inner"])
                        and result == ptr and m.get("access") == "public"):
                    self.getters[m["id"]] = ptr
        self.accessors[name] = (base, ptr, ints, fields)
        self.accessor_ids[d["id"]] = name

    def fields_of(self, cls: str):
        """The fields of the root class of an accessor class."""
        while self.accessors[cls][0] is not None:
            cls = self.accessors[cls][0]
        return self.accessors[cls][3]

    def getter(self, e: dict) -> Node:
        """`input.data()` for a kernel parameter `input` of a tensor accessor class: the
        parameter's buffer pointer, as a pointer value."""
        ref = e.get("referencedDecl", {})
        kids = e.get("inner", [])
        member = kids[0] if kids else {}
        obj = member.get("inner", [{}])[0] if member.get("inner") else {}
        while obj.get("kind") in ("ImplicitCastExpr", "ParenExpr") and len(obj.get("inner", [])) == 1:
            obj = obj["inner"][0]
        oref = obj.get("referencedDecl", {})
        if (len(kids) != 1 or ref.get("id") not in self.getters or member.get("kind") != "MemberExpr"
                or member.get("isArrow") or obj.get("kind") != "DeclRefExpr" or oref.get("id") not in self.holders):
            self.fail("the only call of a method is `p.data()` for a tensor accessor p that is a parameter of the "
                      "kernel, on a method whose body is `return data_;`")
        ptr = self.getters[ref["id"]]
        return Node("var", self.ctype(ptr), self.holders[oref["id"]])

    def constant(self, owner: str, d: dict):
        """`static constexpr int N = 2;` in a struct: a name for a number. Its initializer is
        made of int literals, constants declared before it, and + - * / %."""
        inits = [k for k in d.get("inner", []) if not k.get("kind", "").endswith("Attr")]
        if (d.get("storageClass") != "static" or not d.get("constexpr") or len(inits) != 1 or d.get("init") != "c"
                or " ".join(self.resolve(d["type"]["qualType"]).split()) != "const int"):
            self.fail(f"struct {owner}: the only member that is not a field is `static constexpr int NAME = "
                      f"constant;`, found {d.get('name', '')}")

        def fold(n: Node) -> int:
            if n.op == "int" and n.type == "int":
                v = n.value
            elif n.op == "binary" and n.type == "int" and n.value in ("+", "-", "*", "/", "%"):
                a, b = fold(n.kids[0]), fold(n.kids[1])
                if n.value in ("/", "%") and b == 0:
                    self.fail(f"struct {owner}: {d['name']} divides by zero")
                v = {"+": a + b, "-": a - b, "*": a * b, "/": a // max(b, 1), "%": a % max(b, 1)}[n.value]
            else:
                self.fail(f"struct {owner}: {d['name']} is an int made of int constants and + - * / %")
            if not 0 <= v <= 2 ** 31 - 1:
                self.fail(f"struct {owner}: {d['name']} is not between 0 and INT_MAX")
            return v

        self.constants[d["id"]] = fold(self.value(inits[0]))

    def several_gpus(self):
        """The lines of a text that runs on several GPUs (docs/multi-gpu.md), as written;
        kernels.py gives them their meaning."""
        lines = list(_RANKS.finditer(self.src))
        if len(lines) > 1:
            self.fail("one `// lemma: ranks` line")
        ranks = ()
        if lines:
            words = lines[0][1].split()
            ranks = tuple((words[k], int(words[k + 1])) for k in range(0, len(words), 2))
            if len({a for a, _ in ranks}) != len(ranks) or len(ranks) > 2 or any(n < 1 for _, n in ranks):
                self.fail(f"`{lines[0][0].strip()}`: one or two mesh axes, each named once, of at least one rank")
        axes = {a for a, _ in ranks}
        splits, rank_params, peers = {}, {}, {}
        for m in _SPLIT.finditer(self.src):
            if m[1] in splits or m[3] not in axes:
                self.fail(f"`{m[0].strip()}`: {m[1]} is split once, over an axis of the ranks line")
            splits[m[1]] = (int(m[2]), m[3])
        for m in _RANK.finditer(self.src):
            axis = m[2] or (ranks[0][0] if len(ranks) == 1 else None)
            if m[1] in rank_params or axis not in axes:
                self.fail(f"`{m[0].strip()}`: the parameter is named once, with a mesh axis of the ranks line "
                          "(which may be left out when there is one)")
            rank_params[m[1]] = axis
        for m in _PEER.finditer(self.src):
            coords = dict(w.split("=", 1) for w in m[3].split())
            if m[1] in peers or m[1] in rank_params or not set(coords) <= axes or len(coords) != len(m[3].split()):
                self.fail(f"`{m[0].strip()}`: a parameter named once, and each coordinate an axis of the ranks line, "
                          "given once")
            peers[m[1]] = (m[2], coords)
        for m in _PEERS.finditer(self.src):
            if m[1] in peers or m[1] in rank_params or m[3] not in axes:
                self.fail(f"`{m[0].strip()}`: a parameter named once, and a mesh axis of the ranks line")
            peers[m[1]] = (m[2], m[3])       # a table: entry v is the rank whose coordinate along the axis is v
        if not ranks and (splits or rank_params or peers):
            self.fail("split, rank and peer lines need a `// lemma: ranks` line")
        return ranks, splits, rank_params, peers

    def name(self, d: dict) -> str:
        name = self.fresh(d["name"])
        self.vars[d["id"]] = name
        return name

    def fresh(self, base: str) -> str:
        name, k = base, 1
        while name in self.used:
            k += 1
            name = f"{base}#{k}"
        self.used.add(name)
        return name

    def function(self, d: dict) -> Node:
        self.who = d["name"]
        self.used = set()
        self.addresses = set()
        attrs = {k.get("kind") for k in d.get("inner", [])}
        kind = "global" if "CUDAGlobalAttr" in attrs else "device" if "CUDADeviceAttr" in attrs else None
        if kind is None:
            self.fail("a function is `__global__` or `__device__`")
        if d.get("variadic") or d.get("storageClass") not in (None, "static"):
            self.fail("unsupported function declaration")
        result = self.ctype(d["type"]["qualType"].split("(")[0].strip())
        if result == "narrow":
            self.fail("a function returns int, not an integer of another width")
        if result.endswith("&"):
            self.fail("a function returns a value, not a reference")
        if kind == "global" and result != "void":
            self.fail("a kernel returns void")
        params, body, defaults = [], None, {}
        self.inputs = set()
        for k in d.get("inner", []):
            if k.get("kind") == "ParmVarDecl":
                if "name" not in k:
                    self.fail("unnamed parameter")
                key = self.closure_key(k["type"]["qualType"])
                if key is not None:
                    # A closure passed to a function template (`VecOp&& op`): the function that the lambda was made
                    # into, and what it captured, which the instance takes as parameters of its own.
                    if kind != "device" or key not in self.lambdas:
                        self.fail(f"parameter {k['name']}: a closure is a parameter of a function template, made by a "
                                  "lambda that is declared earlier")
                    fname, captured = self.lambdas[key]
                    names = []
                    for cname, ctype_c in captured:
                        pname = self.fresh(f"{k['name']}${cname}")
                        params.append(Node("param", ctype_c, pname, ()))
                        names.append(Node("var", ctype_c, pname))
                    self.closures[k["id"]] = (fname, tuple(names))
                    continue
                if k["id"] in self.cells and not k.get("capture"):
                    self.fail(f"parameter {k['name']}: a lambda captures a parameter by reference")
                held_by = " ".join(self.resolve(k["type"]["qualType"]).split()).removeprefix("const ")
                if held_by in self.accessors:
                    # a tensor accessor, by value: the buffer pointer it holds is the parameter
                    if kind != "global":
                        self.fail(f"parameter {k['name']}: a tensor accessor is a parameter of a kernel")
                    ptr = self.accessors[held_by][1]
                    params.append(Node("param", ptr.replace(" *", "*"), self.name(k),
                                       (element(ptr), "accessor", held_by, self.accessors[held_by][2])))
                    self.holders[k["id"]] = params[-1].value
                    if params[-1].type == "const float*" and params[-1].kids[0] == "float":
                        self.inputs.add(params[-1].value)
                    continue
                by_reference = " ".join(self.resolve(k["type"]["qualType"]).split()) == "const float &"
                if by_reference and kind == "global":
                    self.fail(f"parameter {k['name']}: a kernel takes a float by value")
                # `const float& x`: the float itself while nothing writes the object it names, which the
                # lifter checks at each call (`Kernel.argument`); it is read as a float parameter
                try:
                    ctype = "float" if by_reference else self.ctype(k["type"]["qualType"])
                    if ctype in ("bool*", "const bool*"):
                        # `const bool* p = nullptr;` is read as a local alone: a parameter of the type is
                        # unsupported, as it was before that local was read
                        qual = " ".join(self.resolve(k["type"]["qualType"]).split())
                        raise Reject(f"{self.who}: unsupported type `{qual}`")
                except Reject as e:
                    if k["name"] in (self.restricts if kind == "device" else self.kernel_restricts).get(d["name"], ()):
                        raise Reject(f"{e}; the parameter is `__restrict__`, which is read on a pointer to a type the "
                                     "reader reads") from None
                    raise
                if ctype == "narrow":
                    self.fail(f"parameter {k['name']}: an integer of another width than int is read only "
                              "from a buffer")
                # a buffer's element type, as stored, for the launcher and across kernels
                held = ((element(self.resolve(k["type"]["qualType"])),)
                        if ctype.endswith("*") and "struct " not in ctype else ("const&",) if by_reference else ())
                params.append(Node("param", ctype, self.name(k), held))
                if kind == "global" and params[-1].type == "const float*" and held == ("float",):
                    self.inputs.add(params[-1].value)
                given = [i for i in k.get("inner", []) if not i.get("kind", "").endswith("Attr")]
                if given:
                    # `int width = warpSize`, `unsigned mask = 0xffffffff`: a default argument is read where the
                    # function is declared, as a constant, and a call that leaves the argument out passes it
                    if len(given) != 1 or kind != "device" or ctype not in ("int", "uint"):
                        self.fail(f"parameter {k['name']}: a default argument is an int or unsigned constant of "
                                  "a `__device__` function")
                    dv = self.value(given[0])
                    if dv.op != "int":
                        self.fail(f"parameter {k['name']}: a default argument is a number written as one (`32`, `warpSize`, "
                                  "`0xffffffff`), with no conversion of its type")
                    defaults[len(params) - 1] = dv
            elif k.get("kind") == "CompoundStmt":
                self.signatures[d["name"]] = tuple(params)
                self.defaults[d["name"]] = tuple(defaults.get(i) for i in range(len(params)))
                self.find_cells(k)
                body = self.stmt(k)
                self.addresses_stay(body)
            elif k.get("kind") not in ("CUDAGlobalAttr", "CUDADeviceAttr", "CUDAHostAttr", "AlwaysInlineAttr"):
                self.fail(f"unsupported {k.get('kind')}")
        # The pointer parameters that were written `__restrict__` (`device_restricts`). The text the
        # reader reads has the word blanked out, and the lifter holds each call to the promise.
        written = set((self.restricts if kind == "device" else self.kernel_restricts).get(d["name"], ()))
        declared = [k["name"] for k in d.get("inner", []) if k.get("kind") == "ParmVarDecl"]
        by_name = {n: p for n, p in zip(declared, params)}
        # a pointer to a buffer's elements, to a struct or to a float, int ...: not a table of pointers
        if written and (not written <= set(by_name)
                        or any(not by_name[w].type.endswith("*") or by_name[w].type.endswith("**") for w in written)):
            self.fail("`__restrict__` is read on a pointer parameter of a `__device__` function or a kernel, to a "
                      "type the reader reads (not to a pointer)")
        return Node("function", result, (kind, d["name"], frozenset(by_name[w].value for w in written)), (*params, body))

    # -- statements ----------------------------------------------------------

    def stmt(self, s: dict) -> Node:
        kind = s.get("kind")
        kids = s.get("inner", [])
        if kind == "CompoundStmt":
            return Node("block", kids=tuple(self.stmt(k) for k in kids))
        if kind == "DeclStmt":
            decls = tuple(self.decl(k) for k in kids)
            return decls[0] if len(decls) == 1 else Node("block", value="declarations", kids=decls)
        if kind == "NullStmt":
            return Node("block")
        if kind == "BreakStmt":
            return Node("break")
        if kind == "ReturnStmt":
            return Node("return", kids=tuple(self.value(k) for k in kids))
        if kind == "IfStmt":
            if s.get("hasInit") or s.get("hasVar") or len(kids) not in (2, 3):
                self.fail("unsupported form of if")
            return Node("if", kids=(self.value(kids[0]), *(self.stmt(k) for k in kids[1:])))
        if kind == "ForStmt":
            if len(kids) != 5 or kids[1]:
                self.fail("unsupported form of for")
            init, _, cond, step, body = kids
            if not init or not cond or not step:
                self.fail("a for loop needs its initializer, condition and increment")
            # The condition and the increment run once an iteration; they are read once, as
            # values. A call there that could store is refused, like one in an arm of `?:`.
            first = self.stmt(init)
            self.unsure += 1
            try:
                test, advance = self.value(cond), self.stmt(step)
            finally:
                self.unsure -= 1
            return Node("for", kids=(first, test, advance, self.stmt(body)))
        if kind == "BinaryOperator" and s.get("opcode") == ",":
            # `a += 1, b = a`: the left statement, then the right, in order (C++ sequences a comma)
            return Node("block", value="comma", kids=(self.stmt(kids[0]), self.stmt(kids[1])))
        if kind in ("BinaryOperator", "CompoundAssignOperator") and s.get("opcode", "").endswith("="):
            op = s["opcode"]
            if op in ("==", "!=", "<=", ">="):
                self.fail("a comparison is not a statement")
            if op not in ("=", "+=", "-=", "*=", "/=", "<<=", ">>="):      # (<<= and >>= only step a lane's loop counter)
                self.fail(f"unsupported assignment {op}")
            return Node("assign", value=op, kids=(self.place(kids[0]), self.value(kids[1])))
        if kind == "UnaryOperator" and s.get("opcode") in ("++", "--"):
            target = self.place(kids[0])
            one = Node("int", target.type, 1)
            return Node("assign", value="+=" if s["opcode"] == "++" else "-=", kids=(target, one))
        if kind in ("CallExpr", "LambdaCallExpr"):
            self.alone = s
            call = self.value(s)
            return Node("sync") if call.value == "__syncthreads" else Node("eval", kids=(call,))
        if kind == "CXXOperatorCallExpr" and len(kids) == 3:
            # `a = b;` for two structs of one type. A struct the reader knows declares no
            # operator of its own (`record`), so this is C++'s own assignment: b's fields are
            # copied into a's.
            callee, left, right = kids
            while callee.get("kind") == "ImplicitCastExpr" and len(callee.get("inner", [])) == 1:
                callee = callee["inner"][0]
            ref = callee.get("referencedDecl", {})
            target, source = self.place(left), self.value(right)
            if (callee.get("kind") != "DeclRefExpr" or ref.get("kind") != "CXXMethodDecl" or ref.get("name") != "operator="
                    or not target.type.startswith("struct ") or target.type[-1] in "*&]" or source.type != target.type):
                self.fail("the only operator of a struct is the assignment of another of its type")
            return Node("assign", value="=", kids=(target, source))
        if (kind in ("ExprWithCleanups", "ParenExpr") or (kind == "ImplicitCastExpr" and s.get("castKind") == "NoOp")
                ) and len(kids) == 1:
            # (the library shows the end of a full expression as a conversion that changes nothing)
            return self.stmt(kids[0])
        self.fail(f"unsupported statement {kind}")

    # -- lambdas and function templates ---------------------------------------------------------
    #
    # A lambda is read as the function it is: `[&x, y](a) { body }` is a `__device__` function of the captured
    # things and the parameters, named by where the lambda is written. A float captured by reference is a
    # `float*` parameter, because the variable it names is a one-element array of the thread's own (`cell`: x is
    # x[0] wherever it is named); one captured by value is a parameter of its own, given the value it had where
    # the lambda was made. A closure is only ever named: called, or passed to a function template, which is read
    # as the instance clang made for that call, its closure parameters taken as the captures of the lambda.
    # Nothing else is done with a closure: it is not copied, stored, returned or passed to anything else.

    _CLOSURE = re.compile(r"^(?:const )?\(lambda at [^)]*:(\d+):(\d+)\)(?: ?(?:&&|&))?$")

    def closure_key(self, qual: str) -> str | None:
        """"L:C" for the spelling of a lambda's closure type (`(lambda at file:L:C)`, perhaps a reference), else None."""
        m = self._CLOSURE.match(" ".join(qual.split()))
        return f"{m[1]}:{m[2]}" if m else None

    def find_cells(self, node):
        """Every float local that a lambda inside `node` captures by reference: it is read as a cell."""
        stack = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, list):
                stack.extend(n)
            elif isinstance(n, dict):
                if n.get("kind") == "LambdaExpr":
                    for (name, by_ref), c in zip(self.capture_items(n), [k for k in n["inner"] if k.get("kind") == "LambdaCapture"]):
                        if by_ref:
                            if " ".join(c["type"]["qualType"].split()) != "float":
                                self.fail(f"a lambda captures {name} by reference: only a float local (not const) is")
                            self.cells.add(c["referencedDecl"]["id"])
                stack.extend(n.get("inner", []))

    def capture_items(self, e: dict) -> list:
        """The capture list of a lambda expression, `[&x, y]`: (name, by reference) for each, as written; nothing
        else (no default capture, `this`, initializer, pack) is read."""
        tokens = e.get("captureList")
        refs = [k for k in e.get("inner", []) if k.get("kind") == "LambdaCapture"]
        if tokens is None:
            self.fail("a lambda lists what it captures: [&x, y]")
        items, now = [], []
        for t in [*tokens, ","] if tokens else []:
            if t == ",":
                items.append(now)
                now = []
            else:
                now.append(t)
        parsed = []
        for item in items:
            if len(item) == 2 and item[0] == "&" and item[1].isidentifier():
                parsed.append((item[1], True))
            elif len(item) == 1 and item[0].isidentifier() and item[0] != "this":
                parsed.append((item[0], False))
            else:
                self.fail("a lambda captures variables by name, by reference or by value: [&x, y]")
        if len(parsed) != len(refs) or any(name != r.get("referencedDecl", {}).get("name") for (name, _), r in zip(parsed, refs)):
            self.fail("a lambda lists what it captures: [&x, y]")
        return parsed

    def cell_decl(self, d: dict, attrs: list, inits: list) -> Node:
        """`float x = e;` where a lambda captures x by reference: `float x[1]` and the store of e into x[0]."""
        if (attrs or d.get("constexpr") or d.get("storageClass") or len(inits) > 1 or (inits and d.get("init") != "c")
                or self.ctype(d["type"]["qualType"]) != "float" or " ".join(d["type"]["qualType"].split()) != "float"):
            self.fail(f"{d['name']}: a float that a lambda captures by reference is declared `float {d['name']} = e;`")
        value = self.value(inits[0]) if inits else None
        name = self.name(d)
        cell = Node("decl", "float[1]", (name, False), ())
        if value is None:
            return cell
        target = Node("index", "float", None, (Node("var", "float*", name), Node("int", "int", 0)))
        return Node("block", value="declarations", kids=(cell, Node("assign", value="=", kids=(target, value))))

    def lambda_decl(self, d: dict, attrs: list, inits: list) -> Node:
        """`auto op = [&x, y](params) { body };`: reads the lambda as a function (above) and names the closure."""
        if attrs or d.get("constexpr") or d.get("storageClass") or len(inits) != 1 or d.get("init") != "c":
            self.fail(f"{d['name']}: a closure is declared `auto name = [captures](params) {{ body }};`")
        e = inits[0]
        while e.get("kind") in ("ImplicitCastExpr", "ExprWithCleanups", "CXXConstructExpr", "MaterializeTemporaryExpr",
                                "ParenExpr") and len(e.get("inner", [])) == 1:
            e = e["inner"][0]
        key = self.closure_key(d["type"]["qualType"])
        if e.get("kind") != "LambdaExpr" or self.closure_key(e.get("type", {}).get("qualType", "")) != key:
            self.fail(f"{d['name']}: a closure is made by a lambda expression, not copied from another")
        if self.in_instance or key in self.lambdas or e.get("isConst") is not True:
            self.fail(f"{d['name']}: a lambda is declared once, in a function that is not a template, and is not `mutable`")
        result = e.get("result")
        if result is None:
            self.fail(f"{d['name']}: the lambda's result type is not known")
        refs = [k for k in e["inner"] if k.get("kind") == "LambdaCapture"]
        params = [k for k in e["inner"] if k.get("kind") == "ParmVarDecl"]
        bodies = [k for k in e["inner"] if k.get("kind") == "CompoundStmt"]
        # (a capture by value also lists the expression that copies it: the variable's name)
        copies = [k for k in e["inner"] if k.get("kind") not in ("LambdaCapture", "ParmVarDecl", "CompoundStmt")]
        by_value = [r["referencedDecl"]["id"] for (_, by_ref), r in zip(self.capture_items(e), refs) if not by_ref]
        if (len(bodies) != 1 or any(k.get("kind") != "DeclRefExpr" for k in copies)
                or sorted(k.get("referencedDecl", {}).get("id") for k in copies) != sorted(by_value)):
            self.fail(f"{d['name']}: unsupported lambda")
        fname = f"lambda@{key}"
        if fname in self.functions:
            self.fail(f"{fname} is defined twice")
        synthetic, arguments, snapshots, captured = [], [], [], []
        for (cname, by_ref), c in zip(self.capture_items(e), refs):
            rid = c["referencedDecl"]["id"]
            if rid not in self.vars:
                self.fail(f"{cname}: a lambda captures a local variable or a parameter of the function it is in")
            qual = " ".join(c["type"]["qualType"].split())
            if by_ref:
                ptype = "float *"       # (find_cells made it a cell, which a `float*` parameter reaches)
                arguments.append(Node("var", "float*", self.vars[rid]))
            else:
                ptype, ctype_c = qual, self.ctype(qual)
                if ctype_c.startswith(("struct ", "float[")) or ctype_c.endswith(("&", "**")):
                    self.fail(f"{cname}: a lambda captures a number or a pointer by value")
                # what it held when the closure was made, kept in a local of its own, which the call is given
                if rid in self.cells:
                    held = Node("index", "float", None, (Node("var", "float*", self.vars[rid]), Node("int", "int", 0)))
                else:
                    held = Node("var", ctype_c, self.vars[rid])
                hidden = self.fresh(f"{cname}${d['name']}")
                snapshots.append(Node("decl", ctype_c, (hidden, False), (held,)))
                arguments.append(Node("var", ctype_c, hidden))
            synthetic.append({"kind": "ParmVarDecl", "name": cname, "id": rid, "type": {"qualType": ptype}, "capture": True})
            captured.append((cname, "float*" if by_ref else self.ctype(qual)))
        outer = {c["referencedDecl"]["id"]: self.vars[c["referencedDecl"]["id"]] for c in refs}
        function = {"kind": "FunctionDecl", "name": fname, "id": f"lambda:{key}", "type": {"qualType": f"{result} ()"},
                    "inner": [{"kind": "CUDADeviceAttr"}, *synthetic, *params, bodies[0]]}
        self.functions[fname] = self.aside(function)
        self.vars.update(outer)         # the captured variables are what the function they were made in calls them
        self.lambdas[key] = (fname, tuple(captured))
        self.closures[d["id"]] = (fname, tuple(arguments))
        return Node("block", value="declarations", kids=tuple(snapshots))

    def aside(self, d: dict, instance: bool = False) -> Node:
        """Read a function in the middle of reading another: what the first held is put back after."""
        saved = (self.who, self.used, self.inputs, self.addresses, self.alone, self.unsure, dict(self.vars), self.in_instance)
        self.alone, self.unsure, self.in_instance = None, 0, instance
        try:
            return self.function(d)
        finally:
            (self.who, self.used, self.inputs, self.addresses, self.alone, self.unsure, self.vars,
             self.in_instance) = saved

    def instance(self, ref: dict) -> str:
        """The function that an instance of a function template is: read once, from what clang made of it."""
        d = ref["instance"]
        key = (ref.get("usr"), " ".join(d.get("type", {}).get("qualType", "").split()))
        if key[0] is None or d.get("kind") != "FunctionDecl" or not any(k.get("kind") == "CompoundStmt" for k in d.get("inner", [])):
            self.fail("a call of a function template that clang has no definition of")
        if key not in self.instances:
            name = f"{d['name']}<{sum(1 for n in self.instances.values() if n.startswith(d['name'] + '<')) + 1}>"
            self.instances[key] = name
            self.templated.add(name)
            if any(self.closure_key(k.get("type", {}).get("qualType", "")) for k in d.get("inner", [])
                   if k.get("kind") == "ParmVarDecl"):
                self.closure_instances.add(name)
            self.functions[name] = self.aside(dict(d, name=name), instance=True)
        return self.instances[key]

    def closure_decl(self, a: dict) -> str | None:
        """The declaration id of the closure that an argument names, or None where it is no closure."""
        while a.get("kind") in ("ImplicitCastExpr", "ParenExpr", "MaterializeTemporaryExpr") and len(a.get("inner", [])) == 1:
            a = a["inner"][0]
        if a.get("kind") != "DeclRefExpr" or self.closure_key(a.get("type", {}).get("qualType", "")) is None:
            return None
        ref = a.get("referencedDecl", {}).get("id")
        if ref not in self.closures:
            self.fail("a closure is named by the variable it was made into, or the parameter that took it")
        return ref

    def closure_of(self, a: dict) -> tuple:
        shut = self.closure_decl(a)
        if shut is None:
            self.fail("a closure is called by the name of the variable or parameter that holds it")
        return self.closures[shut]

    def decl(self, d: dict) -> Node:
        if d.get("kind") in ("TypedefDecl", "TypeAliasDecl"):
            self.alias(d)
            return Node("block")
        if d.get("kind") != "VarDecl" or "name" not in d:
            self.fail(f"unsupported declaration {d.get('kind')}")
        attrs = [k for k in d.get("inner", []) if k.get("kind", "").endswith("Attr")]
        inits = [k for k in d.get("inner", []) if not k.get("kind", "").endswith("Attr")]
        shared = any(k["kind"] == "CUDASharedAttr" for k in attrs)
        if self.closure_key(d["type"]["qualType"]) is not None:
            return self.lambda_decl(d, attrs, inits)
        stored = re.fullmatch(r"cub::BlockReduce<float, (\d+)>::TempStorage", d.get("canonical", ""))
        if stored:
            return self.temp_storage(d, attrs, inits, int(stored[1]))
        if d["id"] in self.cells:
            return self.cell_decl(d, attrs, inits)
        # clang gives a __shared__ array static storage; nothing else may be static
        storage = d.get("storageClass")
        if (any(k["kind"] != "CUDASharedAttr" for k in attrs) or (d.get("constexpr") and (shared or len(inits) != 1))
                or storage not in ((None,) if not shared else (None, "static"))):
            self.fail(f"unsupported declaration of {d['name']}")
        if " ".join(d["type"]["qualType"].split()).removeprefix("const ") == "float4" and not shared:
            return self.vector(d, inits)
        held = " ".join(self.resolve(d["type"]["qualType"]).split()).removeprefix("const ")
        if held in self.functors:
            # `Max r;`: a function object holds nothing, so there is nothing to declare
            if shared or storage is not None or any(k.get("kind") != "CXXConstructExpr" or k.get("inner") for k in inits):
                self.fail(f"unsupported declaration of {d['name']}: a function object is declared `{held} r;`")
            self.functor_vars[d["id"]] = held
            return Node("block")
        ctype = self.ctype(d["type"]["qualType"])
        if shared and ctype == "float" and not inits and d.get("init") is None:
            # `__shared__ float s;`: one float, which every block has its own of. It is read as `float s[1]`
            # and every use of the name as `s[0]` (`value`): there is nothing more to a scalar in shared memory.
            self.shared_scalars.add(d["id"])
            return Node("decl", "float[1]", (self.name(d), True), ())
        if shared and not ctype.startswith("float[") or (shared and "][" in d["type"]["qualType"]):
            self.fail("__shared__ declares a float array of one dimension, or one float")
        if d.get("constexpr") and (ctype not in ("int", "uint", "long", "bool", "float") or len(inits) != 1):
            # `constexpr int n = 1 << 6;`: a local int, unsigned, bool or float whose value clang computes at compile
            # time, so that it is the constant its initializer is; it is const, and the text never assigns it
            self.fail(f"unsupported declaration of {d['name']}: constexpr is for a scalar with its value")
        if ctype in ("void", "narrow") or (ctype == "bool" and (shared or len(inits) != 1)) or ctype.endswith("&") or ctype.startswith("struct ") and "[" in ctype:
            self.fail(f"unsupported type for {d['name']}")
        if ctype.startswith("struct ") and not ctype.endswith("*"):
            # A struct of the thread's own: `S v;` holds nothing yet, `S v = e;` is a copy of e.
            if len(inits) == 1 and d.get("init") == "call" and inits[0].get("kind") == "CXXConstructExpr" \
                    and not inits[0].get("inner"):
                inits = []
            if len(inits) > 1 or (inits and d.get("init") != "c"):
                self.fail(f"unsupported initializer for {d['name']}: a struct is declared `S v;` or `S v = value;`")
            init = tuple(self.value(k) for k in inits)
            if init and init[0].type != ctype:
                self.fail(f"unsupported initializer for {d['name']}")
            return Node("decl", ctype, (self.name(d), False), init)
        if ctype in ("bool*", "const bool*"):
            # `const bool *mask = nullptr;`: a pointer that points at nothing and is moved (`mask += n`) and never
            # read from or compared: the lifter refuses every use of it but the move (`kernels._Moved`)
            if shared or len(inits) != 1 or d.get("init") != "c":
                self.fail(f"unsupported declaration of {d['name']}: a pointer to bool is declared `bool *p = nullptr;`")
            init = (self.value(inits[0]),)
            if init[0].op != "null":
                self.fail(f"unsupported initializer for {d['name']}: a pointer to bool starts as nullptr")
            return Node("decl", ctype, (self.name(d), False), init)
        if (ctype.startswith("float[") and d.get("init") == "list" and len(inits) == 1 and not shared
                and inits[0].get("kind") == "InitListExpr" and "][" not in d["type"]["qualType"]):
            # `float sum[2] { 0.0f };`: the first elements are the values in braces and the rest are zero (C++'s
            # own aggregate initialization): a declaration and an assignment to each element
            n = int(ctype[6:-1])
            values = [self.value(k) for k in inits[0].get("inner", [])]
            if len(values) > n or any(v.type != "float" for v in values):
                self.fail(f"unsupported initializer for {d['name']}: the braces hold floats, no more than the array")
            name = self.name(d)
            decls = [Node("decl", ctype, (name, False), ())]
            for k in range(n):
                v = values[k] if k < len(values) else Node("float", "float", 0.0)
                decls.append(Node("assign", value="=", kids=(
                    Node("index", "float", None, (Node("var", "float*", name), Node("int", "int", k))), v)))
            return Node("block", value="declarations", kids=tuple(decls))
        if len(inits) > 1 or (inits and d.get("init") != "c"):
            self.fail(f"unsupported initializer for {d['name']}")
        if inits and "[" in ctype:
            self.fail("an array has no initializer")
        init = tuple(self.value(k) for k in inits)
        if init and init[0].type == "addr":
            if (ctype != "uint" or shared or " ".join(self.resolve(d["type"]["qualType"]).split()).removeprefix("const ")
                    != "unsigned long long"):
                self.fail(f"{d['name']} holds an address: it is declared `uintptr_t`, which is `unsigned long long`")
            held = self.name(d)
            self.addresses.add(held)
            return Node("decl", "addr", (held, False), init)
        return Node("decl", ctype, (self.name(d), shared), init)

    def addresses_stay(self, body: Node):
        """A number made of an address (`reinterpret_cast<uintptr_t>(p)`, type "addr") is held in a local
        declared with it and used only as an operand of `&`, the one operation the lifter knows of it:
        `addr & 15`, the remainder of the address by a power of two that the launcher's buffers are
        aligned to. It is not assigned, converted, compared, passed, returned or added to."""
        stack = [body]
        while stack:
            n = stack.pop()
            if not isinstance(n, Node):
                continue
            for k in n.kids:
                if not isinstance(k, Node):
                    continue
                if k.type == "addr" and k.op != "decl" and not (
                        (n.op == "binary" and n.value == "&" and not all(x.type == "addr" for x in n.kids))
                        or (n.op == "decl" and n.type == "addr" and k.op == "cast")):
                    self.fail("an address (uintptr_t) is declared with `uintptr_t a = reinterpret_cast<uintptr_t>(p);` "
                              "and only masked with `&`: `a & 15`")
            stack.extend(n.kids)

    def vector(self, d: dict, inits: list) -> Node:
        """`float4 v = *(const float4*)(p + i);`, four floats read at once: v.x is p[i], v.y
        is p[i + 1], v.z p[i + 2] and v.w p[i + 3]. It is read as those four reads. p is a
        `const float*` parameter of the kernel, a buffer that no launch writes while it reads
        it, so the four floats are what they were when the kernel began. The address must be
        a multiple of 16 bytes, or the GPU stops the launch with an error: it is never read
        from anywhere else. A float4 is only read, by its parts."""
        why = "a float4 is declared as four floats read from a kernel's const float* parameter: `float4 v = *(const float4*)(p + i);`"
        if len(inits) != 1 or d.get("init") != "c":
            self.fail(why)
        e = inits[0]
        for kinds in (("ExprWithCleanups",), ("CallExpr", "CXXConstructExpr"), ("MaterializeTemporaryExpr",),
                      ("ImplicitCastExpr",)):
            # the copy that initializes it: clang spells it as a construction from the value read
            if e.get("kind") in kinds:
                inner = e.get("inner", [])
                if len(inner) != 1 or (e.get("kind") == "ImplicitCastExpr" and e.get("castKind") != "NoOp"):
                    self.fail(why)
                e = inner[0]
        while e.get("kind") == "ParenExpr" and len(e.get("inner", [])) == 1:
            e = e["inner"][0]
        if e.get("kind") != "UnaryOperator" or e.get("opcode") != "*" or len(e.get("inner", [])) != 1:
            self.fail(why)
        cast = e["inner"][0]
        while cast.get("kind") == "ParenExpr" and len(cast.get("inner", [])) == 1:
            cast = cast["inner"][0]
        if (cast.get("kind") not in ("CStyleCastExpr", "CXXReinterpretCastExpr") or len(cast.get("inner", [])) != 1
                or " ".join(cast["type"]["qualType"].split()) != "const float4 *"):
            self.fail(why)
        pointer = cast["inner"][0]
        if " ".join(pointer.get("type", {}).get("qualType", "").split()) != "const float *":
            self.fail(why)
        base, offset = self.address(self.value(pointer), why)
        stack = [offset]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "call":
                    # The offset is read once by C++ and once for each of the four floats here.
                    self.fail("a float4 is read at an address that calls no function")
                stack.extend(n.kids)
        name = self.name(d)
        self.vectors[d["id"]] = name
        decls = []
        for k, part in enumerate("xyzw"):
            at = Node("int", "int", k) if offset is None else Node("binary", offset.type, "+", (offset, Node("int", offset.type, k)))
            decls.append(Node("decl", "float", (f"{name}.{part}", False), (Node("index", "float", "const", (base, at)),)))
        return Node("block", value="declarations", kids=tuple(decls))

    def address(self, node: Node, why: str) -> tuple[Node, Node | None]:
        """A kernel's `const float*` parameter plus a whole number: the parameter and the number."""
        if node.op == "var" and node.value in self.inputs:
            return node, None
        if node.op == "binary" and node.value == "+":
            a, b = node.kids
            if b.type in ("int", "uint"):
                base, offset = self.address(a, why)
                return base, b if offset is None else Node("binary", b.type, "+", (offset, b))
        self.fail(why)

    def place(self, e: dict) -> Node:
        """Something assigned to: a variable or an element."""
        node = self.value(e, place=True)
        if node.op not in ("var", "index", "member", "deref"):
            self.fail("assignment to something that is neither a variable nor an element")
        if node.op in ("index", "deref") and node.value == "const":
            self.fail("assignment through a const pointer")
        # Nothing on the way to the place is const: not the struct a field is taken from,
        # nor what a pointer on the way points at. C++ says so of every assignment unless a
        # field is `mutable` or a cast took the const away, and neither is read (`record`,
        # `cast`); this holds the tree itself to it, whatever let it through.
        at = e
        while at.get("kind") in ("MemberExpr", "ArraySubscriptExpr", "ParenExpr", "ImplicitCastExpr") or (
                at.get("kind") == "UnaryOperator" and at.get("opcode") == "*"):
            if not at.get("inner"):
                break
            at = at["inner"][0]
            if " ".join(at.get("type", {}).get("qualType", "").split()).startswith("const "):
                self.fail("assignment through a const pointer or into a const struct")
        return node

    # -- values --------------------------------------------------------------

    unsure = 0      # how many expressions around this one C++ may evaluate another number of times than once

    def maybe(self, e: dict) -> Node:
        """The value of an arm of `?:`, or of the right side of `&&` or `||`."""
        self.unsure += 1
        try:
            return self.value(e)
        finally:
            self.unsure -= 1

    def value(self, e: dict, place: bool = False) -> Node:
        kind = e.get("kind")
        kids = e.get("inner", [])
        if kind in ("ParenExpr", "ExprWithCleanups", "ConstantExpr", "MaterializeTemporaryExpr") and len(kids) == 1:
            # (a temporary bound to a reference is the value it holds: the lifter gives it a place)
            return self.value(kids[0], place)
        if kind == "ImplicitCastExpr" or kind in ("CStyleCastExpr", "CXXStaticCastExpr", "CXXFunctionalCastExpr",
                                                  "CXXReinterpretCastExpr"):
            return self.cast(e, place)
        limit = None
        if kind == "CXXMemberCallExpr":              # (libclang_tree: a static member is called through its class)
            limit = e.get("referencedDecl", {}).get("id")
        elif kind == "CallExpr" and kids:             # (the clang program's dump: a call of the function itself)
            callee = kids[0]
            while callee.get("kind") == "ImplicitCastExpr" and len(callee.get("inner", [])) == 1:
                callee = callee["inner"][0]
            limit = callee.get("referencedDecl", {}).get("id") if callee.get("kind") == "DeclRefExpr" else None
        if limit in self.limits:
            # `std::numeric_limits<float>::infinity()` is +infinity, `quiet_NaN()` a NaN: the lifter reads the
            # first only as the start of a maximum (-INF) and refuses the second wherever it is evaluated
            if len(kids) != 1:
                self.fail("std::numeric_limits<float>::infinity() and quiet_NaN() take no argument")
            return Node("inf", "float", 1) if self.limits[limit] == "infinity" else Node("nan", "float")
        if kind == "CXXMemberCallExpr":
            return self.block_reduce(e) if e.get("referencedDecl", {}).get("name") == "Reduce" else self.getter(e)
        ctype = self.ctype(e["type"]["qualType"])
        if kind == "IntegerLiteral":
            if ctype not in _INTS:
                self.fail("integer literals are int, unsigned or long")
            return Node("int", ctype, int(e["value"]))
        if kind == "CXXBoolLiteralExpr":
            return Node("int", "bool", int(bool(e["value"])))
        if kind == "UnaryExprOrTypeTraitExpr" and e.get("name") in ("sizeof", "alignof") and ctype in _INTS:
            # `sizeof(float)`: the operand is spelled as the type, and only the scalars that are four bytes
            # for every CUDA target are known. Of anything else (a struct, a class that the prelude models, a
            # pointer, a double) the size is not clang's constant here: the models of the library classes are not
            # their headers' layouts. So it is refused.
            size = {"float": 4, "int": 4, "unsigned int": 4, "unsigned": 4}.get(e.get("argType", {}).get("qualType"))
            if size is None:
                self.fail("sizeof and alignof are read for the type float, int or unsigned, written out")
            return Node("int", ctype, size)
        if kind == "FloatingLiteral":
            return Node("float", "float", float(e["value"]))
        if kind == "DeclRefExpr":
            ref = e.get("referencedDecl", {})
            if ref.get("id") in self.cells and ref["id"] in self.vars:
                held = Node("var", "float*", self.vars[ref["id"]])
                return Node("index", "float", None, (held, Node("int", "int", 0)))       # the cell: x is x[0]
            if ref.get("id") in self.shared_scalars:
                held = Node("var", "float*", self.vars[ref["id"]])
                return Node("index", "float", None, (held, Node("int", "int", 0)))       # s is s[0]
            if ref.get("id") in self.vars:
                held = self.vars[ref["id"]]
                return Node("var", "addr" if held in self.addresses else ctype, held)
            if ref.get("id") in self.constants and ctype == "int":
                return Node("int", "int", self.constants[ref["id"]])      # a struct's static constexpr int
            self.fail(f"{ref.get('name')!r} is not a local variable or a parameter")
        if kind == "MemberExpr":
            base = kids[0] if kids else {}
            ref = base.get("referencedDecl", {})
            if base.get("kind") == "DeclRefExpr" and ref.get("id") in self.thread and e.get("name") in ("x", "y", "z"):
                return Node("thread", "uint", (self.thread[ref["id"]], e["name"]))
            if base.get("kind") == "DeclRefExpr" and ref.get("id") in self.vectors and e.get("name") in ("x", "y", "z", "w"):
                if place:
                    self.fail("a float4 is only read")
                return Node("var", "float", f"{self.vectors[ref['id']]}.{e['name']}")
            if len(kids) == 1 and not (base.get("kind") == "DeclRefExpr" and ref.get("id") in self.thread):
                # A field of a struct: `v.x`, `v.elts`, `p->x` (which is `(*p).x`).
                whole = self.value(kids[0], place)
                if e.get("isArrow") and whole.type.endswith("*") and "struct " in whole.type:
                    whole = Node("deref", whole.type.removeprefix("const ")[:-1],
                                 "const" if whole.type.startswith("const ") else None, (whole,))
                record = self.records.get(whole.type[7:]) if whole.type.startswith("struct ") else None
                found = [f for f in (record.fields if record else ()) if f[0] == e.get("name")]
                if found:
                    # its type, and the cell of the struct it starts at
                    return Node("member", found[0][1], (found[0][0], found[0][2]), (whole,))
            self.fail("the only members are threadIdx, blockIdx, blockDim and gridDim .x .y .z, a float4's "
                      ".x .y .z .w, and the fields of a struct")
        if kind == "ArraySubscriptExpr" and ctype.startswith("float["):
            self.fail("a row of a two-dimensional array is subscripted again: `a[i][j]`")
        if kind == "ArraySubscriptExpr" and len(kids) == 2 and self.plane(kids[0]) is not None:
            # `a[i][j]` of `float a[M][N]`: the array is its rows one after the other, so it is element
            # `i * N + j` of the flat array; each index is checked against its own bound, since two indices
            # that are out of their rows can still add up to a place inside the array
            name, rows, columns, i = self.plane(kids[0])
            j = self.value(kids[1])
            if j.type not in ("int", "uint") or i.type not in ("int", "uint"):
                self.fail("a subscript is array[int][int]")
            flat = Node("binary", "int", "+", (Node("binary", "int", "*", (Node("inrange", "int", rows, (i,)),
                                                                           Node("int", "int", columns))),
                                               Node("inrange", "int", columns, (j,))))
            return Node("index", "float", None, (Node("var", "float*", name), flat))
        if kind == "ArraySubscriptExpr":
            base, index = self.value(kids[0]), self.value(kids[1])
            if not base.type.endswith("*") or index.type not in _INTS:
                self.fail("a subscript is pointer[int]")
            if base.type == "const float**":
                # a table of peer pointers: its element is a pointer to another rank's memory
                return Node("index", "const float*", "const", (base, index))
            # the element's type; `value` records that it may not be assigned
            return Node("index", base.type.removeprefix("const ")[:-1],
                        "const" if base.type.startswith("const ") else None, (base, index))
        if kind == "UnaryOperator":
            op = e.get("opcode")
            if op == "&":
                # The address of a struct, or of an element of an array of structs: a pointer
                # to a place the lifter knows. Nothing else has its address taken.
                a = self.value(kids[0], place=True)
                if (a.op in ("var", "member", "index", "deref") and a.type.startswith("struct ")
                        and a.type[-1] not in "*&]" and ctype in (a.type + "*", "const " + a.type + "*")):
                    return Node("addr", ctype, None, (a,))
                self.fail("& takes the address of a struct")
            a = self.value(kids[0])
            if op == "*" and a.type.endswith("*") and a.type != "const float**":
                pointee, const = a.type.removeprefix("const ")[:-1], "const" if a.type.startswith("const ") else None
                if pointee.startswith("struct "):
                    return Node("deref", pointee, const, (a,))
                return Node("index", pointee, const, (a, Node("int", "int", 0)))      # *p is p[0]
            if op == "-" and a.type in ("float", "int"):
                return Node("unary", ctype, "-", (a,))
            if op == "+":
                return a
            if op == "!" and a.type == "bool":
                return Node("unary", "bool", "!", (a,))
            self.fail(f"unsupported unary operator {op} on {a.type}")
        if kind == "BinaryOperator":
            op = e.get("opcode")
            if op not in ("+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!=", "&&", "||", "<<", ">>", "&"):
                self.fail(f"unsupported operator {op}")
            a = self.value(kids[0])
            b = self.maybe(kids[1]) if op in ("&&", "||") else self.value(kids[1])
            return Node("binary", ctype, op, (a, b))
        if kind == "ConditionalOperator":
            c, a, b = self.value(kids[0]), self.maybe(kids[1]), self.maybe(kids[2])
            return Node("select", ctype, kids=(c, a, b))
        if kind == "CXXOperatorCallExpr" and len(kids) >= 2:
            # `r(x, y)` for a function object r: the call of its operator(), whose object holds nothing. The
            # operator comes first, then the object, then the arguments.
            op = kids[0]
            while op.get("kind") == "ImplicitCastExpr" and len(op.get("inner", [])) == 1:
                op = op["inner"][0]
            ref = op.get("referencedDecl", {})
            if op.get("kind") != "DeclRefExpr" or ref.get("kind") != "CXXMethodDecl" or ref.get("name") != "operator()":
                self.fail("the only operators read are the assignment of structs and the call of a function object")
            obj = kids[1]
            while obj.get("kind") in ("ImplicitCastExpr", "ParenExpr") and len(obj.get("inner", [])) == 1:
                obj = obj["inner"][0]
            if (obj.get("kind") != "DeclRefExpr" or obj.get("referencedDecl", {}).get("id") not in self.functor_vars
                    or self.functors.get(self.functor_vars[obj["referencedDecl"]["id"]]) != self.user.get(ref.get("id"))):
                self.fail("a call of operator() is `r(x, y)` for a local function object r")
            kind, kids = "CallExpr", [kids[0], *kids[2:]]
        if kind in ("CallExpr", "LambdaCallExpr"):
            leading = ()
            if kind == "LambdaCallExpr":
                # `closure(args)`: a call of the function that the lambda was made into, given what it captured
                (name, leading), (args, who) = self.closure_of(kids[0]), (kids[1:], "user")
            else:
                callee, *args = kids
                while callee.get("kind") == "ImplicitCastExpr":
                    callee = callee["inner"][0]
                ref = callee.get("referencedDecl", {})
                if callee.get("kind") == "DeclRefExpr" and "instance" in ref:
                    name, who = self.instance(ref), "user"
                elif callee.get("kind") != "DeclRefExpr" or ref.get("id") not in {**self.builtin, **self.user}:
                    self.fail("a call names a built-in or a function defined earlier in this file")
                else:
                    name = self.builtin.get(ref["id"]) or self.user[ref["id"]]
                    who = "builtin" if ref["id"] in self.builtin else "user"
            result = self.ctype(e["type"]["qualType"])
            alone, self.alone = e is self.alone, None
            def passed(i: int, a: dict) -> Node:
                if a.get("kind") != "CXXDefaultArgExpr":
                    return self.value(a)
                # an argument the call leaves out, where the callee declares a default: that constant
                if who != "user" or i >= len(self.defaults.get(name, ())) or self.defaults[name][i] is None:
                    self.fail(f"call of {name}: one argument for each parameter")
                return self.defaults[name][i]
            values = list(leading)
            for a in args:
                shut = self.closure_decl(a)
                values.extend(self.closures[shut][1] if shut is not None else (passed(len(values), a),))
            values = tuple(values)
            if who == "user":
                params = self.signatures[name]
                if len(params) != len(values):
                    self.fail(f"call of {name}: one argument for each parameter")
                for prm, v in zip(params, values):
                    if "struct " not in prm.type:
                        continue
                    # A struct is passed as itself: by value a copy, by reference the struct
                    # the argument names (or, for a const reference, a temporary holding the
                    # argument's value), by pointer its address.
                    want = prm.type.removeprefix("const ").removesuffix("&")
                    if v.type.removeprefix("const ") != want:
                        self.fail(f"call of {name}: parameter {prm.value} takes a {want}")
                    if prm.type[-1] in "&*" and not prm.type.startswith("const ") and not alone:
                        # C++14 does not order the operands of an expression. A call that can
                        # write a struct of its caller is read only where nothing else is
                        # evaluated around it: as a statement of its own.
                        self.fail(f"call of {name}: it is passed a struct it can write, so it is a statement "
                                  "of its own")
            def converted(a):
                while a.get("kind") == "ParenExpr" and len(a.get("inner", [])) == 1:
                    a = a["inner"][0]
                return a.get("kind") == "ImplicitCastExpr" and a.get("castKind") == "FloatingCast"
            if who == "user" and (any(v.op == "convert" and not (v.type in _INTS and v.kids[0].type in (*_INTS, "bool"))
                                      for v in values) or any(converted(a) for a in args)):
                # NVRTC knows functions clang was not shown. An argument of exactly the
                # parameter's type cannot be a better match for one of those.
                self.fail(f"call of {name}: pass each argument with its parameter's own type (no conversion "
                          "between int and float or between floating types)")
            if who == "user" and any(v.op == "convert" for v in values):
                # an integer of one type for a parameter of another (`threadIdx.x` for an int): a hidden overload
                # of the same name could be the better match, so the launcher has NVRTC confirm there is none
                # (`Plan.assumes`), which it cannot for a template: an instance is read so only where it takes a
                # closure, which a library function does not
                if name in self.templated and name not in self.closure_instances:
                    self.fail(f"call of {name}: pass each argument with its parameter's own type (an integer of "
                              "another type is converted only for a function that is not a template, or one that "
                              "takes a lambda)")
                self.converted.add(name)
            if who == "user" and self.unsure and any(
                    (v.type.endswith("*") and not v.type.startswith("const "))
                    or (prm.type.endswith("&") and not prm.type.startswith("const "))
                    for prm, v in zip(self.signatures[name], values)):
                # The equations take both arms of `c ? a : b`, both sides of `&&` and `||`, and
                # the condition and increment of a loop, as values read once. C++ runs one arm
                # only, and a loop's header once an iteration: a store made there happens
                # another number of times than the one the equations assume.
                self.fail(f"call of {name} where C++ may not evaluate it exactly once: it is passed memory it can write")
            if who == "user" and self.unsure:
                # The lifter holds the call to the same from its side: it refuses a store or a
                # write to the caller's memory made while such a call runs, however it got there.
                return Node("call", result, name, (Node(who, value="maybe"), *values))
            if who == "builtin" and name in CUDA_MATH:
                return self.cuda_math(name, values, args, converted)
            if who == "builtin" and name in CONVERSIONS:
                return values[0]                # the same real, in another floating type
            if who == "builtin" and name in HALF_MATH:
                op = HALF_MATH[name]
                if op == "neg":
                    return Node("unary", "float", "-", values)
                if op in ("+", "-", "*", "/"):
                    return Node("binary", "float", op, values)
                name = op
            return Node("call", result, name, (Node(who), *values))
        if kind == "CXXConstructExpr":
            # A struct built from another of its type: C++'s own copy, since a struct the
            # reader knows declares no constructor (`record`).
            if (len(kids) == 1 and ctype.startswith("struct ") and ctype[-1] not in "*&]"
                    and self.ctype(kids[0]["type"]["qualType"]) == ctype):
                return self.value(kids[0])
            self.fail("a struct is built as a copy of another of its type")
        self.fail(f"unsupported expression {kind}")

    def plane(self, e: dict):
        """For `a[i]` of a local `float a[M][N]` (possibly seen through the conversion to a pointer to its first
        row): the variable's name, M, N and the index i. Otherwise None."""
        while (e.get("kind") == "ParenExpr" or (e.get("kind") == "ImplicitCastExpr"
                                                and e.get("castKind") == "ArrayToPointerDecay")) and len(e.get("inner", [])) == 1:
            e = e["inner"][0]
        if e.get("kind") != "ArraySubscriptExpr" or len(e.get("inner", [])) != 2:
            return None
        base, index = e["inner"]
        while (base.get("kind") == "ParenExpr" or (base.get("kind") == "ImplicitCastExpr"
                                                   and base.get("castKind") == "ArrayToPointerDecay")) \
                and len(base.get("inner", [])) == 1:
            base = base["inner"][0]
        shape = re.fullmatch(r"float\[(\d+)\]\[(\d+)\]", " ".join(self.resolve(base.get("type", {}).get("qualType", "")).split()))
        if base.get("kind") != "DeclRefExpr" or not shape:
            return None
        var = self.value(base)
        if var.op != "var" or int(shape[1]) < 1 or int(shape[2]) < 1:
            self.fail("unsupported two-dimensional array")
        return var.value, int(shape[1]), int(shape[2]), self.value(index)

    def cuda_math(self, name: str, values: tuple, args: list, converted) -> Node:
        """`max`, `min`, `__expf`, `__fdividef`, `__int_as_float` and `__shfl_xor_sync`: CUDA's functions
        of floats (`max` and `min` also of ints), read for floats passed as floats. CUDA has `max` for every number type and
        `__shfl_xor_sync` for ints and half floats as well: an argument that clang had to convert
        to the float the prelude declares may call another function in NVRTC, so it is refused."""
        def bare(n: Node) -> Node:
            while n.op == "convert":
                n = n.kids[0]
            return n
        if name != "__int_as_float" and (any(v.op == "convert" for v in values)
                                         or any(converted(a) for a in args)):
            self.fail(f"call of {name}: pass each argument with the type of its parameter (no conversion between "
                      "int and float or between floating types: NVRTC may choose another overload)")
        if name in ("max", "min"):
            # CUDA's max and min exist for every number type; the prelude declares them for two floats
            # and for two ints, and an argument of exactly such a type picks that overload (no
            # conversion was applied above): the real function of the two.
            if len(values) != 2 or len({v.type for v in values}) != 1 or values[0].type not in ("float", "int"):
                self.fail(f"{name} is read for two floats or for two ints")
            if values[0].type == "float":
                return Node("call", "float", "fmaxf" if name == "max" else "fminf", (Node("builtin"), *values))
            return Node("call", "int", "imax" if name == "max" else "imin", (Node("builtin"), *values))
        if name in ("__expf", "exp"):
            return Node("call", "float", "expf", (Node("builtin"), *values))
        if name == "__fdividef":
            return Node("binary", "float", "/", values)
        if name == "__int_as_float":
            bits = bare(values[0])
            if bits.op != "int" or bits.value != 0x7f800000:
                self.fail("__int_as_float is read for 0x7f800000, the bits of +infinity, and no other number")
            return Node("inf", "float", 1)
        # __shfl_xor_sync(mask, value, laneMask[, width]): every lane of a warp, in one butterfly step
        if len(values) not in (3, 4):
            self.fail("__shfl_xor_sync takes a mask, a value, a lane mask and a width")
        if values[1].type != "float" or values[2].type not in ("int", "uint", "long"):
            self.fail("__shfl_xor_sync shuffles a float by an integer lane mask")
        # The mask and the width are read where the shuffle runs (`kernels._Kernel.shuffle`): they may be
        # parameters of a function that has them by default (`unsigned mask = 0xffffffff`, `int width = warpSize`).
        width = values[3] if len(values) == 4 else Node("int", "int", 32)
        return Node("call", "float", name, (Node("builtin"), values[1], values[2], values[0], width))

    @staticmethod
    def consts(qual: str) -> str:
        """Where a type has its consts: clang's spelling with every name replaced by `T`, and
        without the const of a pointer that is itself const (`float *const`: what it points
        at is not). `const float *` is `const T *`."""
        out = []
        for word in qual.replace("*", " * ").replace("&", " & ").split():
            if word in ("const", "*", "&"):
                out.append(word)
            elif not out or out[-1] != "T":
                out.append("T")
        return " ".join(out[:-1] if out[-2:] == ["*", "const"] else out)

    def cast(self, e: dict, place: bool) -> Node:
        kind, inner = e.get("castKind"), e["inner"][0]
        if kind == "NullToPointer":
            # `nullptr` where a pointer is wanted: the null pointer, which only a comparison reads
            # (`kernels._Kernel.condition`). Nothing else gives a null: a buffer is bound to every
            # pointer parameter, and a pointer plus a number is not null.
            while inner.get("kind") == "ParenExpr" and len(inner.get("inner", [])) == 1:
                inner = inner["inner"][0]
            to = self.ctype(e["type"]["qualType"])
            if inner.get("kind") != "CXXNullPtrLiteralExpr" or not to.endswith("*"):
                self.fail("only the literal nullptr is converted to a pointer")
            return Node("null", to)
        if kind == "PointerToIntegral":
            # `reinterpret_cast<uintptr_t>(p)`: where p points, as a number. The reader gives it a type of
            # its own, "addr", which is only ever masked with a constant (`addresses_stay`): what the
            # lifter knows of it is p's place in its buffer, and the launcher's promise about the
            # buffers' own addresses.
            if (e.get("kind") not in ("CXXReinterpretCastExpr", "CStyleCastExpr") or place
                    or " ".join(self.resolve(e["type"]["qualType"]).split()) != "unsigned long long"):
                self.fail("an address is read as `reinterpret_cast<uintptr_t>(p)` or `(uintptr_t)p`, where uintptr_t "
                          "is `unsigned long long`")
            a = self.value(inner)
            if a.type not in ("float*", "const float*", "int*", "const int*") and not (
                    a.type.endswith("*") and "struct " in a.type and not a.type.endswith("**")):
                self.fail("an address is taken of a pointer to float, int or a struct")
            return Node("cast", "addr", "address", (a,))
        frm, to = (self.consts(n.get("type", {}).get("qualType", "")) for n in (inner, e))
        if e.get("kind") != "ImplicitCastExpr":
            # A cast written in the text. It is a value: one that could be assigned to, or
            # have its address taken, is a cast to a reference, which is not read. And it
            # never takes a const away, as `(float2&)v` and `(float*)p` do for a const v and
            # a pointer p to const: const is what says that a function does not write what
            # it is passed, and the rules on calls below rest on it.
            if place:
                self.fail("a cast is a value: it is not assigned to, and its address is not taken")
            if (frm.startswith("const ") and not to.startswith("const ")) or (
                    kind == "NoOp" and to not in (frm, "const " + frm)):
                self.fail(f"a cast from `{inner.get('type', {}).get('qualType')}` to `{e['type']['qualType']}` takes "
                          "a const away, or is no cast the reader knows")
        elif kind == "NoOp" and frm.endswith("*") and frm.startswith("const ") and not to.startswith("const "):
            self.fail("unsupported conversion from a pointer to const")       # (C++ has none: not clang's tree)
        if e.get("kind") == "CXXReinterpretCastExpr":
            # `reinterpret_cast<V*>(p)`: the same address, read as another type. Both types are
            # float (the four-byte type itself, not a floating type of another width) or a
            # struct, which is made of four-byte cells: the cells p points at are then the
            # cells of a V, one for one. The lifter checks the address against V's alignment
            # where it is used, and that an integer is never read from a float's cell.
            def pointee(node):
                m = re.fullmatch(r"(?:const )?(\w+) \*(?:const)?", " ".join(self.resolve(node["type"]["qualType"]).split()))
                return m[1] if m and (m[1] == "float" or m[1] in self.records) else None
            if kind not in ("BitCast", "NoOp") or pointee(e) is None or pointee(inner) is None:
                self.fail("reinterpret_cast is from a pointer to float or to a struct, to a pointer to float "
                          "or to a struct")
            return Node("cast", self.ctype(e["type"]["qualType"]), "view", (self.value(inner),))
        if kind in ("LValueToRValue", "NoOp", "ArrayToPointerDecay"):
            a = self.value(inner, place)
            if kind == "ArrayToPointerDecay":
                if a.op == "member" and "[" in a.type:
                    # an array inside a struct: a pointer to its first element
                    return Node("decay", self.ctype(e["type"]["qualType"]), None, (a,))
                if a.op != "var" or "[" not in a.type:
                    self.fail("unsupported array expression")
                return Node("var", "float*", a.value)
            return a
        a = self.value(inner)
        to = self.ctype(e["type"]["qualType"])
        if kind == "ConstructorConversion" and to.startswith("struct ") and a.type == to:
            return a                    # `S(v)` for a struct v of type S: a copy of it
        if kind == "IntegralCast" and a.type in (*_INTS, "bool") and to in _INTS:
            return Node("convert", to, kids=(a,))
        if kind == "IntegralToFloating" and a.type in _INTS and to == "float":
            return Node("convert", "float", kids=(a,))
        if kind == "FloatingCast" and a.type == "float" and to == "float":
            return a                    # from one floating type to another: the same real
        if kind == "IntegralToBoolean" and a.type in _INTS:
            return Node("binary", "bool", "!=", (a, Node("int", a.type, 0)))
        self.fail(f"unsupported conversion {kind} from {a.type} to {to}")
