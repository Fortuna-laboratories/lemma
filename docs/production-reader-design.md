<!-- Draft notes by a design agent that was stopped early: sections 1 to 3 only, not reviewed. They record what libclang and NVRTC were found to do. Treat them as advice, check any claim you rely on, and keep this file true as the reader changes. -->
# The reader for production kernels: design for waves 1 to 5

This is the design for the trusted work of `benchmarks/production/PLAN.md`, items I1 to I16a,
and for what the prover items next to them (P1 to P4) receive from it. It changes nothing under
`lemma/`. Each item is meant to be built by someone who reads only this page, PLAN.md,
PORTING.md and the two modules' docstrings. Where PLAN.md and PORTING.md differ, PORTING.md wins.

Facts marked **(checked)** were observed in this container while writing: libclang 18.1.1 through
`clang.cindex`, NVRTC 12.9.86 through `benchmarks/production/nvrtc_check.py` (compile only, no
GPU), CCCL 12.9.27. Everything else is design and has not run.

Terms used below. An **instance** is a function as clang instantiated it for one call (a template
with its arguments filled in). A **model** is a set of declarations the reader shows clang in
place of a CUDA or CCCL header. A **cell** is the storage of one scalar. A **joined value** is one
value for every thread after a branch that depends on the thread.

## 1. Decisions

1. **The executor's value domain grows; there is no rewriting pass.** Structs, references,
   pointers, closures and vector types become values of `kernels._Kernel`. Scalar replacement as a
   separate pass would be a second trusted reading of C++ whose output nobody sees.
2. **clang resolves, the reader copies.** Names, overloads, template arguments, captures, layouts
   and constant expressions are taken from clang's answer. The reader re-implements C++ in one
   place only (brace lists, section 3.3), and that place is fenced.
3. **Templates are read as instances, never as patterns** (section 3.2).
4. **One symbolic thread, always.** A branch on the thread never forks the reading: its arms are
   joined into one value with exact index arithmetic (section 4.4). Shuffles need this anyway: the
   value on another lane is the same expression at another lane.
5. **Every index in a lifted expression is in range for every value of its variables**, in arms
   that are selected and in arms that are not. No reading relies on an unselected arm being ignored.
6. **No new node in the core calculus and no change to the Bend semantics in waves 1 to 5.**
   Integer and real case distinctions use `//`, `%` and the existing `Select` on index equality;
   minus infinity never reaches a definition (I14).
7. **A user declaration may not take a name NVRTC already has** (rule A2). This closes a false
   positive that exists today (section 2.2).
8. **What the reader assumes about NVRTC's types is compiled by NVRTC at launch**: the plan
   carries `static_assert` lines, and the launcher appends them to the text (rule A5).
9. **Headers: no host header, ever.** An allowlist of toolkit and CCCL headers, each replaced by
   a model that a test checks against the real header on disk (rule A4).
10. **The dialect is stated in the text** (`// lemma: std c++17`), read by the reader and the
    launcher alike. Four of the ten ports need C++17 (rule A8).

## 2. Agreeing with NVRTC

clang parses for the reader; NVRTC (an EDG front end, run as a JIT) compiles for the GPU. Every
rule here keeps the two from reading different programs. They are numbered because the items and
the tests refer to them.

### A1. Text (I1)

After the screen, translation phases 1 to 3 are the identity except for comments: no line ends
in a backslash (blanks after it ignored), inside a comment or outside; no `??` anywhere; no
carriage return, form feed or vertical tab. Bytes above 127, quotes, apostrophes and backslashes
that do not end a line are allowed inside comments only. In code, a string literal is allowed in
two places, `extern "C"` and the message of a `static_assert`; it holds printable ASCII without
`"` or backslash, and no identifier touches its opening quote (no `R"`, `u8"`, `L"`).

### A2. Names

**A namespace-scope function or variable the candidate declares, in any namespace, may not be
named like a function, variable or macro NVRTC has before the first line of the text.** Members
of a class are exempt: member lookup never reaches the global scope.

Why. NVRTC resolves a call among the candidate's functions and its own; clang sees only the
candidate's and the prelude's. Today's rule (exact argument types for user calls) does not close
this, because a qualification conversion is not a conversion node. **(checked)** This text lifts
today to `o[t] = x[t]`, while NVRTC's PTX holds `atom.global.add.f32`: it calls its own
`atomicAdd(float*, float)`, a better match than the user's `const float*`:

    __device__ float atomicAdd(const float* p, float v) { return v; }
    // lemma: launch f grid 1 block 4
    __global__ void f(float* o, const float* x) { int t = threadIdx.x; o[t] = atomicAdd(o + t, x[t]); }

The same happens with a user template `max<T>` against NVRTC's `max(float, float)` (PTX holds
`max.f32`) once templates are read. A user function with exactly a builtin's signature replaces
it in NVRTC (checked for `rsqrtf`, `max`, `exp`); the rule refuses that too, since PORTING.md
already forbids it.

How. Two layers. `lemma/cuda_names.py` holds a frozen set, generated by
`benchmarks/production/cuda_names.py` from the toolkit headers on disk and from probing NVRTC;
`_Reader.unit` refuses a declaration whose name is in it, and keeps refusing every `__` name that
is not CUDA's. Because the set may be incomplete, the launcher also asks NVRTC itself: before
compiling, it compiles one probe text, `static const int NAME = 0;` for each namespace-scope
function and variable name the candidate declares. **(checked)** NVRTC rejects that line exactly
when it has the name (`atomicAdd`, `fmaf`, `make_float2`, `warpSize`: "declaration is
incompatible with ..."), and accepts it otherwise. A rejected probe refuses the launch.

### A3. Calls

- **A user function**: clang and NVRTC now rank the same candidates. If the name has one
  declaration in the file (one function or one template), any standard conversion clang applied
  to an argument is accepted: there is nothing to rank. If the name is overloaded, today's rule
  stays: every argument has its parameter's type, and now also its cv-qualification.
  rmsnorm passes `threadIdx.x` (unsigned) to `int tid` in an upstream statement, so the first
  half is needed.
- **A CUDA function the prelude or a model declares**: the prelude declares a subset of NVRTC's
  overloads. An exact match in a subset is the best match in the whole set, so arguments in
  *discriminating* positions have exactly the parameter's type. A position is *fixed* when every
  NVRTC overload of that name and arity has the same type there (the mask, lane and width of
  `__shfl_*_sync`); a standard conversion is accepted there. `MODELS` records which is which.
  `max(int, float)` is refused; NVRTC calls it ambiguous **(checked)**.
- **A member function, a constructor, `operator()`**: class scope; resolved as clang says. A
  class with two constructors or two overloads of a method keeps the exact-type rule.
- **Templates**: a function template is accepted when it is the only declaration of its name.
  No partial ordering, no SFINAE between candidates is ever relied on.

### A4. Headers

`_ARGS` gains `-nostdinc -nostdinc++ -target x86_64-unknown-linux-gnu` and one include directory
that holds only models, so clang fails on a host header as NVRTC does **(checked:** `cannot open
source file "cstdint"`**)**. The screen allows `#include <path>` on a line of its own for:

| include | the model declares | first needed by |
|---|---|---|
| none (NVRTC's builtin header) | `PRELUDE`: `float2`, `float4`, `int4`, `uint4`, `make_float2`, `make_float4`, `size_t`, `warpSize`, `__ldg`, `rsqrtf`, `__expf`, `__logf`, `__fdividef`, `exp`/`log`/`sqrt`/`fabs`/`pow` on float, `min`/`max`, `__shfl_*_sync`, `__syncwarp`, `__int_as_float` | I2, I12 |
| `<cuda_fp16.h>`, `<cuda_bf16.h>` | as today | (exists) |
| `<math_constants.h>` | the object-like macros it needs, copied line for line (`CUDART_INF_F`) | I14 |
| `<cuda/std/cstdint>` | the fixed-width typedefs, in `::` and in `cuda::std` **(checked: both)** | I2 |
| `<cuda/std/limits>` | `numeric_limits<float\|int\|long long>`: `infinity`, `max`, `lowest`, `quiet_NaN`, `epsilon` | I14 |
| `<cuda/std/utility>` | `pair` with two public fields and the constructors used, `make_pair` | I4 |
| `<cuda/std/functional>` | `plus<>`, `plus<T>`, with the body `return a + b;` | I13 |
| `<cub/block/block_reduce.cuh>` | `cub::BlockReduce<T, N>`: opaque `TempStorage`, constructor, `Sum`, `Reduce` | I13 |

`namespace std { using namespace ::cuda::std; }` is accepted as written in PORTING.md and nowhere
else may `std` be opened. Any other include is refused, `<cstdint>`, `<cmath>`, `<limits>`,
`<utility>` and `<cfloat>` included (PLAN.md's I2 says to blank them; PORTING.md overrides it).
`<cooperative_groups.h>` and CUB's warp primitives are not needed before wave 6.

A model is checked against the real header in two ways. **Types**: beside each model sits an
agreement text that includes the real header and asserts every modelled declaration, as
`static_assert(same<decltype(max(val<int>(), val<int>())), int>::v, ...)`, `sizeof`, `alignof`
and member types. `tests/test_nvrtc_agreement.py` compiles each with NVRTC (skipped without the
wheels). **(checked)** such a block compiles for the builtins above and a wrong signature fails
it; NVRTC has no `__builtin_offsetof`, so offsets are derived (rule A5). **Meaning**: what a
modelled function computes is trusted. Each entry of `MODELS` cites the header lines it
paraphrases, and the test pins the sha256 of each header per CCCL version reviewed, so a new
version fails until someone reads it again.

### A5. Layout and integer facts

The reader takes sizes, alignments and field offsets from clang's record layout for an LP64
target. Every fact it used goes into `Plan.assumes` as a `static_assert` line: `sizeof(long) ==
8`, `sizeof(void*) == 8`, for each record `sizeof`, `alignof` and each field's type. A record is
used for memory moves only when it is *dense and homogeneous* (all cells one width, `sizeof`
equal to the cells' total), and then C++ fixes the offsets from the declaration order, so no
`offsetof` is needed. The launcher appends the lines to the text inside `namespace lemma_agree`,
which declares no function, so it cannot change the meaning of the text before it. NVRTC then
refuses to build a kernel whose types the reader misjudged, for instance on a platform where
`long` has 32 bits. Checked facts: `(-7)/2 == -3`, `-1 >> 1 == -1`, `0xffffffff` is `unsigned
int`, `sizeof(float2) == alignof(float2) == 8`, `int4` and `float4` are 16 and 16.

### A6. Execution space

**(checked)** In JIT mode NVRTC rejects a function without `__device__`, `__host__ __device__` or
`__global__`: a free function, a member function, a constructor, an unannotated `constexpr`
function even when only used in constants, and every generic lambda. It accepts non-generic
lambdas, implicit special members and methods of class templates that carry `__device__`. It
rejects a namespace-scope variable that is not `const`, `constexpr` or `__device__`. The reader
refuses the same things, so it never gives a meaning to a text NVRTC does not compile.

### A7. Order of evaluation

The executor evaluates left to right. C++14 leaves the order of operands and of arguments open.
So within one full expression: an object is modified at most once, and no object is read by one
operand or argument and modified by another. The reader computes, per operand, the roots it may
write (assignments, `++`, calls that take a non-const reference or pointer, by-reference
captures) and the roots it reads, and refuses a conflict between operands that C++14 does not
sequence. `&&`, `||`, `?:` and the comma sequence their operands. The existing refusal of a
writing call where C++ may not run it exactly once stays.

As built so far (`kernels._Kernel.access`, after the review of vllm-silu-and-mul): the check
is made while the text is executed, on what a call does and not on the types it is passed.
Per full expression, every read and write of a thread's own struct or array is recorded with
the call (made from that expression) it happened in; a call that writes one that the
expression uses anywhere else is refused, and so is any store or write of caller memory by a
call the reader marked as not run exactly once. It is coarser than the rule above (a whole
struct is one root, `&&` and the arguments of a call are not taken as sequenced), which only
costs refusals. **(checked)** NVRTC reads the right side of `ret[i + bump(a)] = a[0]` before
it runs the call; the executor's own order (target first) would have proved the other value.

Three more facts from that review, all **(checked)** against NVRTC:
- const is only as good as the casts the reader accepts. `(float2&)v`, `(float*)p` and
  `const_cast` write through a const reference or pointer, and so does a `mutable` field;
  a callee called behind `i == 7 &&` then never runs on the GPU. The reader refuses every
  cast that drops a const and every struct that is not a POD without mutable fields.
- `cursor.get_tokens()` is wrong for a declaration whose first token comes from a macro: it
  starts at the macro's definition. `libclang_tree._spelled` tokenizes the cursor's own file
  range instead; `is_mutable_field()`, the field's child expressions (bounds, then an
  initializer) and `type.is_pod()` answer what the tokens were used for.
- A pointer to a callee's parameter or local, returned and used, makes NVRTC emit a kernel
  that stores nothing. A function may return a pointer only to what existed before the call.

### A8. Dialect

`// lemma: std c++17` (or `c++14`, the default) is a line of the text. `_ARGS` takes it,
`Plan.std` carries it, and `gpu.py` passes `--std=` from it; no other value is accepted. Staying
on C++14 would cost adamw and groupnorm (structured bindings in upstream statements) and would
force the ports lane to rewrite `namespace at::native {` in groupnorm, layernorm and d03. Under
either dialect the reader accepts the same constructs with the same meaning, because rule A7
refuses what C++17 sequences differently and rule A9 what elision changes. C++17 adds only:
nested namespace definitions and structured bindings. `if constexpr` is not needed and refused.

### A9. Special members

A user-declared copy or move constructor, copy or move assignment, or destructor is refused.
Copies are then memberwise and whether a compiler elides one cannot be observed, in C++14 or
C++17. Members are initialised in the order the class declares them, not the order of the
initialiser list. Virtual functions, virtual bases, unions and bit-fields are refused.

## 3. The reader's tree

### 3.1 Types and nodes

`Node.type` stays a string. New spellings: `"long"` (any signed 64-bit integer: `long`,
`long long`, `int64_t`, `ptrdiff_t`), `"ulong"` (`unsigned long`, `unsigned long long`, `size_t`,
`uintptr_t`), `"double"` (constants only, I15), `"struct NAME"`, `"T*"` and `"const T*"` for any
readable `T`, `"T[N]"` and `"T[N][M]"`, `"T&"` and `"const T&"` on parameters and locals,
`"void*"`. `Unit` gains:

- `records: dict[str, Record]`. `Record(name, fields, size, align)` with
  `fields = ((name, type, byte offset), ...)`, the fields of a base class first. A closure type is
  a record named `lambda@LINE:COL` whose fields are its captures.
- `functions: dict[str, Node]`, keyed by clang's USR, so overloads and instances do not collide.
  `Node("function", kind, key, (params..., body))` with kind `global`, `device`, `method`
  (first parameter `this`, type `"struct R&"`) or `ctor` (`this`, parameters, then one `assign`
  per field in declaration order, then the body).
- `std`, `models` (the headers included), `assumes` (rule A5).

New and changed nodes:

    member    Node("member", T, field, (base,))            base is a record value or place
    init      Node("init", "struct R" | "T[N]", None, kids) one kid per field or element, complete
    addr      Node("addr", "T*", None, (place,))            &place
    deref     Node("deref", T, None, (pointer,))            *p; p->f is member(deref(p))
    cast      Node("cast", "T*", "view", (pointer,))        reinterpret_cast, (T*)p, static_cast from void*
              Node("cast", "ulong", "address", (pointer,))  reinterpret_cast<uintptr_t>(p), (uint64_t)p
    lambda    Node("lambda", "struct lambda@L:C", None, captures)
              capture: Node("capture", T | "T&", name, (var,))
    null      Node("null", "T*")
    call      value is a key of Unit.functions or a name of MODELS; a method's first kid is its object
    bind      Node("bind", "", (names...), (init,))         auto [a, b] = init;   (c++17)
    break, continue                                          statements
    refused   Node("refused", "", why)                       see I3: fails when executed
    for       the increment is a block, so `i += s, j = i` is two statements
    decl      any readable type; a "T&" decl binds the place of its initialiser
    index     the base is a pointer of any view type, or an array place

`sizeof`, `alignof`, enumerators, `constexpr` variables and `static constexpr` members do not
appear: clang evaluates them (`clang_Cursor_Evaluate`) and the reader writes an `int` or `float`
node of the expression's type. `static_assert`, `typedef`, `using` and namespaces leave no node:
clang has already resolved the names. An `int` node of type `"uint"` may hold a value above
INT_MAX; the executor decides what may be done with it (section 4.1).

### 3.2 Instances

**(checked)** Walking a `FUNCTION_TEMPLATE` gives the dependent pattern (`vec_op(tmp)` has
`<dependent type>`). But a call's `cursor.referenced` is the specialization: its children are the
instantiated body with every type resolved, its template arguments are readable, and inside it a
call of a closure refers to the lambda's `operator()`. The same holds for a method of a class
template (`semantic_parent` is `Box<float, 2>` with concrete fields and size).

So `libclang_tree` gains `instance(call) -> dict`: the definition `call.referenced` reaches, in
the JSON shape it uses for a `FunctionDecl`, cached by USR. `_Reader.value` reads a `CallExpr`
by asking for its instance and adding it to `Unit.functions` on first use. A template that is
never called is never read. Local declaration ids are `file:offset:kind`, which two instances of
one template share, so each instance is read by a fresh `_Reader` scope with its own `vars`.
Refused: a call whose `referenced` is still a template or has a dependent type, variadic
templates, template template parameters, and recursion (an instance that reaches itself).

### 3.3 What libclang does not spell out

- **Captures.** `LAMBDA_EXPR` lists explicit captures as `VARIABLE_REF` children, without the
  mode. **(checked)** The closure type's fields give it: `float &` for a capture by reference,
  `int` for a copy, in capture order. The reader accepts three forms and checks each against the
  fields: an explicit list (as many `VARIABLE_REF`s as fields, zipped in order), `[&]` alone
  (every field is a reference) and `[=]` alone (none is). Init-captures, `this`, `mutable`, and
  a list that mixes a default with names are refused. The capture list is read from the lambda's
  own tokens only to tell `[&]` from `[=]`, and must agree with the fields.
- **Brace lists.** `INIT_LIST_EXPR` comes in the written form: no conversion nodes, missing
  elements absent, no marks for elided braces **(checked)**. The reader completes it itself: one
  initialiser per field or element in order; an aggregate member needs its own braces; missing
  trailing members are zero; an initialiser whose type is not the member's is accepted only if
  clang evaluates it to a constant that fits the member, or it is a pointer that gains `const`
  or becomes `const void*`. Anything else is refused. This is the one place the reader applies a
  C++ rule itself.
- **Constructions.** `Acc a(0, 0)`, `Acc a = {..}`, `Acc a{..}` and `return {..}` with a user
  constructor are all `CALL_EXPR -> CONSTRUCTOR`; a struct copy is a call of the implicit copy
  constructor and `a = b` a call of the implicit `operator=`. The reader takes arguments from
  `get_arguments()` and the callee from `referenced`, never from child order, and reads an
  implicit special member as a memberwise copy.
- **Structured bindings** are `UNEXPOSED_DECL '[a, b]'` with one child per name and the
  initialiser **(checked, -std=c++17)**. Accepted for a record with public fields only, by value.

`tests/test_libclang.py` compares `libclang_tree` with the clang program's JSON dump on every
CUDA file; each new cursor kind is added there with a case, in clang's JSON spelling
(`MemberExpr`, `CXXConstructExpr`, `LambdaExpr`, `InitListExpr`, `CXXReinterpretCastExpr`, ...).

## 4. Status of wave 4 (vllm-rmsnorm)

What is built differs from the sketches above in these ways, and the code and its tests are the
reference (`lemma/clang.py` docstring, `lemma/kernels.py` docstring, `tests/test_vllm_rmsnorm_reader.py`):

- **Headers (A4).** Only `<cuda/std/functional>` and `<cub/block/block_reduce.cuh>` are read, and the
  library classes are modelled by declarations in `PRELUDE` that the reader recognises by clang's
  canonical spelling (`cuda::std::plus<void>`, `cub::BlockReduce<float, N>`), not by name. The model
  holds `plus<>` and `BlockReduce<float, N>::Reduce(v, plus, n)`; no `Sum`, no other method. With a
  library header included the reader refuses `#define`, an `_[A-Z]` identifier and the macro names of
  the headers' include closure (`lemma/library_macros.py`, frozen for CUB_VERSION 200802, asserted by
  `Plan.assumes`). The `sha256` of a header per CCCL version is not pinned; the version is.
- **Lambdas (3.3).** Explicit captures only: a float by reference (a one-cell array) or by value.
  A closure is read through the instance clang makes of the function template it is passed to; it is
  never stored or copied. `[&]`, `[=]`, `mutable` and init-captures are refused, not tied to the closure
  type's fields.
- **Templates.** A function template is read only as an instance that takes a closure.
- **Addresses (I11).** `uintptr_t` of a float, int or struct pointer is a value of type "addr" that is
  only masked by a constant of at most 15; the launcher aligns every buffer to 16 bytes and `Plan.alignment`
  makes it check that.
- **Block collectives (I13).** One call, one class. The result is `warp.Reduced`, defined in the first
  thread only.
- **Tests.** `tests/test_libclang.py` compares the two trees on the kinds both have; lambdas, templates,
  and library classes are read through `libclang_tree` only (the clang program's dump does not give an
  instantiation or a canonical class name), so the file has no case for them; their faithful and wrong
  variants are in `tests/test_vllm_rmsnorm_reader.py`.
