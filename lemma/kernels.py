"""What a CUDA program computes.

`lift` takes CUDA as `clang` read it, with the launches its author asked for,
and returns the same computation in the core calculus: one definition
"element [i...] of this buffer equals ..." per stretch of memory a launch
writes. It is the trusted reading of the candidate, so it refuses whatever it
cannot account for.

    // lemma: size n x 1                         (optional: n is how long axis 1 of the input x is)
    // lemma: shape h 1 128                      (optional: the layout of private memory)
    // lemma: launch mlp grid 1 block 128        (one line per launch, in the order they run)
    __global__ void mlp(float* ret, const float* x, const float* w, const float* b,
                        const float* v, const float* c) {
        __shared__ float h[128];
        int t = threadIdx.x;
        float s = b[t];
        for (int k = 0; k < 784; k++) s += x[k] * w[k * 128 + t];
        h[t] = fmaxf(s, 0.0f);
        __syncthreads();
        if (t < 10) {
            float r = c[t];
            for (int k = 0; k < 128; k++) r += h[k] * v[k * 10 + t];
            ret[t] = r;
        }
    }

A launch is read once, for a thread that stands for all of them. Its position
is a variable g ranging over grid * block, so `threadIdx.x` is g % block and
`blockIdx.x` is g / block. (A launch line may say `grid dim3(x, y, z) block dim3(x, y, z)`
instead of numbers: the block is then x * y * z threads, numbered as CUDA numbers them,
x + X * (y + Y * z), so `threadIdx.y` is (g % block) / X % Y and `threadIdx.z` is
(g % block) / (X * Y), and a block's place in its grid likewise. A kernel, or a function it
calls, that uses an axis its launch line does not write is refused, whatever the axis is for:
`block 128` states x only, and a kernel that reads `threadIdx.y` of it is not the program of
an author who launched `dim3(32, 4)` and wrote `block 128` for short. The launcher launches
with the dimensions the line wrote (`Launch.grid_dims`, `block_dims`). CUDA's limits hold:
at most 1024 threads in a block, 1024 x 1024 x 64 in its dimensions, 65535 blocks in y and z of
a grid. Dynamic shared memory (`smem N`) is not read: such a line is no launch line.) Where a condition or the index of a store takes the
lane and the block apart, the position is read as those two variables
instead; where the kernel takes one of them apart further with / and % (the
row and the column of a lane in a tile), as those digits. Running the
kernel's statements on that thread gives, for every store, the element
written and its value as functions of g and of the loops around the store.

The language:

* Sizes. A text that names its sizes can run at other shapes than the one it
  was written at. `// lemma: size n x 1` declares n as the length of axis 1 of
  the input x in the call at hand. A kernel takes it as a parameter `int n`,
  which the launcher passes, and shape and launch lines may use it in place of
  a number, with `+ - * /` and parentheses and no spaces
  (`// lemma: launch attend grid (n*8+255)/256 block 256`). The text is read
  and proved again for every shape it runs at, with n the number it then is,
  so everything else on this page holds at that shape or the text is not used
  there.
* Updates in place. Where an output of the spec is an input with one row
  replaced (`select(v0 == position[0], new, old[v0, ...])`: a cache that takes
  one more entry), `// lemma: update OUTPUT INPUT` declares that the output is
  the input's own memory after the launches. One launch takes the input as
  `float*` and stores the row there, at `position[0]` along the first axis and
  every element of the row once: `keys[(p * B + b) * H + h] = k;` with
  `int p = position[0];`. A launch of this form reads nothing from the buffer. Launches
  before it read the old tensor through a const pointer, launches after it the
  updated one, and the rows it did not store keep what the input held. The other
  form of an update is a launch that rewrites the whole buffer from its own old
  elements (`q[i] = q[i] * 2.0f;`, rotary embedding in place): its one store covers
  every element, and every load of the buffer in that phase is of an element the same
  execution stores, before it stores it (`owned`, `rewrite`, below): it reads nothing
  that another execution writes. Stores that take the thread apart into digits (a row and
  a place in it) are put together by `regroup` only when they are made inside a call; the
  same stores written in the kernel's own loop are refused.
* Buffers. A kernel's parameters are `const float*`, `const int*` or
  `float*`, and each is named after the buffer it is bound to: an input of
  the spec (read through a const pointer), an output of the spec, or private
  memory, which exists from the first launch that writes it. A flat buffer
  holds a tensor in row-major order. `__shared__ float name[n]` declares
  memory for one launch; every block has its own copy, and a thread reaches
  only its block's. `p + offset` is a pointer. `float` stands for every floating
  type (`double`, `__half`, `__nv_bfloat16` hold the reals as `float` does), and
  `int` for an index buffer of any C integer type that holds the spec's indices:
  `signed char`, `unsigned char`, `short`, `unsigned short`, `int`, `unsigned int`,
  `long long`, `unsigned long long`, and `long` and `unsigned long`, which are 64 bits
  wide with NVRTC on Linux (a text with one is launched only where NVRTC confirms
  `sizeof(long) == 8`: `Plan.assumes`). The plan says how wide its elements are
  (`Plan.elements`: `int64` is eight bytes), a buffer holds one element type in every
  kernel that takes it, and a pointer to one integer type is not converted to a pointer
  to another (`(const long*)p` for a `const int*` p, or `long long` and `long`, are
  refused). A plain `char`, a `bool` and any other integer type are refused. An unsigned
  element is a natural number like any other index; what C++ would wrap is refused
  (below, with the integers).
* Values. `int`, `unsigned` and `float` locals; float literals with an `f`
  suffix; `+ - * /`, `expf logf sqrtf fabsf fmaxf fminf fmaf`; integer
  `+ * / % << >>` and `-` (one that may go below zero is read as said below); a thread's own
  `float a[n]`, used at constant positions or at the counters of loops (below);
  `__device__` functions, which are read in place of their calls and return in
  their last statement. A function that writes a struct or an array of its
  caller's is called as a statement of its own, or from an expression that
  uses that struct or array nowhere else. Four floats read at once from a kernel's `const float*`
  parameter, `float4 v = *(const float4*)(p + i);`, are the four reads p[i] to
  p[i + 3] as `v.x` to `v.w` (`clang._Reader.vector`); the GPU stops a launch that
  reads them from an address that is not a multiple of 16 bytes, and every buffer
  starts at one.
  An `int` may be negative where it is used as a number and not as an index: a subtraction that
  may go below zero (`h + 1 - 3`) is a `_Signed`, `pos - neg` of two natural polynomials. It is
  added, subtracted and multiplied exactly, compared with another integer (`a - b < c` is
  `a < c + b`), negated, and made the operand of a branch (below); it is never an index, a
  bound, a divisor or the operand of `/` or `%`, it is not made unsigned, and a comparison with
  an unsigned integer is refused. `x - (x / w) * w` is `x % w`. A branch whose arms only assign
  `int` locals, under a condition on the thread (`if (h_in_max >= 0) { kHmax = k - h_in_max / d; }`),
  is run for every thread with C's own signed arithmetic (`enumerated`: at most 16384 values of
  the variables its integers depend on, every result inside int); a local it assigns holds the
  same value in every thread afterwards, or the branch is refused. Every value in such a
  branch is an int, a long, an unsigned int or a bool, in the condition and in the arms: one
  float anywhere (`(float) a / b > c`) and the branch is not read this way. `const bool` locals are
  constants. The grid-stride loop of CUDA's macro, `for (int i = t; t < n; t += s, i = t)`,
  where the counter `t` is another local than the variable the body sees, is read as
  `if (t < n) { int i = t; body }` when n and s are constants with s >= n (the second value of
  `t` is then not below n, so the loop runs at most once), the body does not assign `t`, and `t`
  is not read after the loop. A tensor accessor parameter (`clang.py`) is its buffer, and the
  plan passes it as `("accessor", buffer, class, ints)`: the launcher does not build it yet and
  refuses to run such a launch.
  A loop of at most SHORT iterations that only accumulates is read as a sum over its counter
  first; `lift(unroll=True)` reads it iteration by iteration instead, the same program spelled
  as the terms added one after another, which `verify.prove_text` tries when the prover cannot
  follow the sum.
  Conditional expressions: `i == j ? a : b` on indices, and on floats the
  forms that are a maximum, a minimum, relu (`x > 0.0f ? x : 0.0f`) or step
  (`x > 0.0f ? 1.0f : 0.0f`).
  `long` and `long long` integers are read as int: every integer stays inside
  -INT_MAX - 1 .. INT_MAX. `long` is taken to be 64 bits wide, as `long long` is; a text
  with a value of type `long` is launched only where NVRTC confirms it (`Plan.assumes`). `typedef` and `using` name a scalar type or a struct.
  `unsigned`, `unsigned long` and `unsigned long long` are one reading, the natural numbers
  up to INT_MAX, where nothing wraps and nothing truncates: a subtraction that may go below
  zero, the unary minus of one, and a conversion to one of an integer that may be negative are
  refused, since C++ wraps them modulo 2^32 or 2^64, and so is a conversion to a narrower
  type of a value that may pass INT_MAX. The elements of a `const unsigned long long*`
  buffer are read the same way: the spec's index bound must be one the type holds.
* `__restrict__` on the pointer parameters of a `__global__` kernel or of a `__device__`
  function is accepted wherever the parameter is a pointer to a type this page reads (any
  floating type, any integer type above, a struct), whatever the function returns, in any
  spelling (`T* __restrict__ p`, `T* const __restrict__ p`, a typedef for `T`); on a local, a
  value, a reference or a pointer to a pointer it is refused. On a kernel it promises nothing
  that Lemma's launches do not already give (distinct buffers). On a helper it is checked at each
  call (`_restrict_arguments`, below). `p != nullptr` and `p == nullptr` on a pointer are
  decided, as below.
* Structs (`clang`: fields of four bytes, no padding). A struct of the
  thread's own, `S v;` or `S v = e;`, is its cells, each holding a float or
  nothing yet. `v.f`, `p->f`, `v.a[k]`, `*p`, `&v`, `p + k` and `p[k]` name
  cells, at constant positions; `a = b` copies a struct, and so does passing
  it or returning it by value. A function may take `S&`, `const S&`, `S*` or
  `const S*`: it then reads and writes the caller's struct itself. A call
  that could write a struct it is passed stands as a statement of its own.
  A pointer to a struct or an array of the thread's own is given its value
  where it is declared, and a function returns none to its own parameters
  or locals.
  `reinterpret_cast` between pointers to float and to structs is the same
  address, so a pointer into a buffer may be read as a pointer to a struct:
  `*q` is then as many floats of the buffer as the struct has cells, and
  `*q = v` stores them all (a float2 moves two floats, an int4 or a struct of
  16 bytes four). `__ldg(p)` is `*p`, for memory the launch does not write.
* Loops are `for (int k = start; k < stop; k += step)`, of six kinds. A
  loop that only accumulates into floats declared outside it (`s += e`,
  `s -= e`, or the single update `s = fmaxf(s, e)`) is a sum or a maximum,
  between constant bounds. Such a loop may also run from a constant, in steps
  of one, up to a bound set by the thread's position or by the counters of the
  loops around it (`for (int j = 0; j < t + 1; j++)`, or from 1 after an
  accumulator that starts at the first term): every thread then adds its own
  terms, as a sum over the first t + 1 rows does. The bound may not be below
  the start for any thread. A loop around stores tells their executions
  apart: it runs between constants, or strides from the thread's own index
  (`for (int j = threadIdx.x; j < n; j += blockDim.x)`). A loop with
  `__syncthreads()` in its body is a loop over tiles: load a tile into
  `__shared__` memory, barrier, use it, barrier. It stands at the top level
  of the kernel, runs between constants, and its body ends with a barrier.
  The `__shared__` memory it stores has the counter as one more axis, and a
  float it accumulates is a sum over the counter. A loop that writes a
  thread's own array at its counter (`for (int a = 0; a < 4; a++) x[a] = e;`,
  or two nested loops and `c[a * 4 + b]`) writes every element once, and the
  array is then one expression of the position: it can be read at any index,
  the counters of the loops around a store among them, which is how a thread
  keeps several outputs. Inside a sum or a loop over tiles, `c[...] += e`
  adds a term to each element, as `s += e` does to a float. A loop around
  stores may also carry floats from one iteration to the next: `float s =
  0.0f; for (int t = 0; t < n; t++) { s += x[t * 16 + c]; out[t * 16 + c] =
  s; }`. It runs between constants, and each float it carries is declared
  just outside it and assigned at the top level of its body; the update of one
  may read another in one direction (a running sum rescaled by a running
  maximum), not both ways. Such a float is a recurrence: a tensor with one row
  more than the loop has iterations, whose row t is what the float held on
  entry to iteration t (`core.Scan`). A loop that stores nothing and carries
  floats is read the same way when it has more than 64 iterations. Any other
  loop is executed iteration by iteration if it has at most 64 of them.
* Branches. `if (index < constant)` splits the threads; the index is the
  thread's position (`blockIdx.x * blockDim.x + threadIdx.x`), or its lane
  `threadIdx.x`, or its block `blockIdx.x`, or the counter of a loop around
  stores. `if (i >= n) return;` at the top of a kernel ends the other
  threads. A condition that is the same for every thread is simply taken.
* Warp shuffles. A launch that calls `__shfl_xor_sync(0xffffffff, v, k)` (a float `v`, a constant
  lane mask `k` below 32, the width 32 if given) is not read for one thread that stands for all
  of them but for the 32 lanes of a warp, one after the other and side by side (`_Warps`): the
  position is 32 * w + lane, the lane a number and the warp w a variable, the block a multiple of
  32 threads. A lane's loop of at most 64 iterations runs iteration by iteration, as C runs it: a
  counter stepped by `k += c`, `k++` below a bound, and the butterfly's own forms, `m *= c`, `m /= c`,
  `m <<= c`, `m >>= c`, `m -= c`, `m--`, `m = m op c`, tested by `<`, `<=`, `>`, `>=` or `!=` against a
  number on either side (`_Kernel.stepped`: the values of the counter are worked out in C's integer
  arithmetic, and a counter that leaves 0..INT_MAX, a shift by 31 or more, a division by 0 and a
  loop that does not end in 64 iterations are refused). A lane's loop of more than 64 iterations is
  not run iteration by iteration: when it stores nothing and carries floats it is read as it is
  in a kernel without shuffles, as recurrences (`carried_loop`; no shuffle may be inside it), and
  any other long loop is refused. `__shared__` memory, `__syncthreads()` and stores of structs are
  refused. A shuffle is where the lanes meet: all 32 reach the same shuffle of the text, through the
  same calls from the same call sites of the text (`warp.Meeting`: two calls of one function are two
  shuffle instructions, which sm_6x does not pair, so lanes that split between them are refused),
  in the same iteration of every loop around it, with the same lane mask, and lane l then holds what
  lane l ^ k held. A lane that has returned, or reached another shuffle, refuses the launch, and so does
  a shuffle in an arm of `?:` that C++ may run for some lanes only: an arm of a float comparison,
  and an arm of an equality of indices that the reader does not decide (`idx[lane] == 3` on a loaded
  index; `w == 1` with `w = threadIdx.x / 32`, and `g == 40` with `g = threadIdx.x`, which depend on
  the thread: the reader holds the lanes one at a time and does not tell that a whole warp takes the
  one arm). The arms of an equality it does decide are read as the one arm that runs. The floats
  that went through shuffles, or that are minus infinity, are folds (`warp.Fold`): the maximum or the
  sum of the values the lanes held, which `max`, `fmaxf`, `+`, assignments, arguments and returns
  carry on, and which every other use turns into an expression of the spec's calculus
  (`warp.realize`): a reduction over the columns `0..n-1` of one formula, checked by substituting
  each column, or else the explicit chain of the leaves. A shuffled value that is not a fold is
  exactly the expression the other lane held (it has arrived when the lanes met), and is used as one
  anywhere. Minus infinity is `-INF` or `-1 * INF` and nothing else (`_not_minus_one`: the factor is
  the unary minus of the literal 1 as an int, a long or a float, carried to float by C's conversions
  or a cast to those types; `(unsigned)-1 * INF` is +infinity on the GPU, `(bool)-1` and
  `(unsigned short)-1` are other numbers, and narrow types and the other spellings are refused). It is
  only the start of a maximum (a fold with no leaf): used as a number, in a sum or compared, it is
  refused. `max`, `__expf` and `__fdividef` are `fmaxf`, `expf` and `/` (`clang.CUDA_MATH`). The stores
  of the lanes to a buffer are put together into one store with one more variable, the lane's place
  in the row (`_Warps.together`), held to what a store is held to. A branch without an else, on a
  condition that the warps below some number meet (`if (row < rows) { ... }`), as the last
  statement of the kernel, ends the other warps: they do nothing after it.
  A buffer updated in place by such a launch is rewritten whole (`update_whole`): every lane
  reads it only where it stores it, and before it stores there (`_Warps.in_place`).
* A warp that keeps several elements in each lane (the softmax of PyTorch's `softmax_warp_forward`:
  rows of 32 * k columns, `float elements[BATCH][k]`, the maximum and the sum taken by shuffles). The
  class: lanes that run the same statements, each storing a few elements of a row at the offsets
  `row * stride + lane + 32 * it`. What is read for it, each by itself:
  - a shuffle's mask may be a `unsigned int` parameter of a `__device__` function whose argument is the
    literal 0xffffffff (`_MASK`; it is read by a shuffle and by nothing else), its width a constant 32
    or `warpSize` (32 on every GPU), also as the default argument of a parameter (`clang`: a default is
    a constant of an int or unsigned parameter; the mask is the literal `0xffffffff` in any spelling of
    that number as unsigned, and a mask held in a local or computed is refused); a maximum written
    `a < b ? b : a` or `a > b ? a : b` on values that went through shuffles is a fold like `max`; and a
    struct whose only member is a non-static, non-virtual `operator()` is a functor (a local of it is
    called as the function it names: `Name r; r(a, b)`, not as a statement and not copied or passed);
  - the maximum of values from several lanes, or a lane's own elements `m = m > e ? m : e`, is one
    `warp.Fold` whose leaves are all of them (duplicates of a leaf dropped: a maximum counts a value
    once);
  - the stores of a lane to one buffer that are not one formula of the lane (it stores at `lane`,
    `lane + 32`, ...) are one store per occurrence, each with the lane as a variable, put together again (`_Warps.stored`, `regrouped`, `warp.by_index`: the arms differ only
    in constants that are a digit of the occurrence), and refused unless every lane stores the same
    number of times;
  - `float a[N] { 0.0f };` and `float a[M][N]` (`a[i][j]` is `a[i * N + j]`, with `i < M` and `j < N`
    each decided, so a column that overflows into the next row is refused), `constexpr` integer and
    float locals, an integer `?:` of which only the arm the condition picks is read, `break` in a loop
    that runs iteration by iteration (only where the condition that precedes it is decided at every
    iteration), and a loop whose counter is halved, multiplied or counted down, with `< <= > >= !=`
    (`stepped`: simulated with C int arithmetic from constants only, at most the unrolling limit);
  - a pointer moved on by `p += n` (a pointer parameter or a local, among the statements every thread runs
    alike: not in a loop or under a condition on the thread; n an integer, not negative), and
    `const bool* mask = nullptr;` moved by `+=` (a null pointer moved is a pointer that nothing reads; a
    store through it is refused),
    `std::numeric_limits<float>::infinity()` (= `CUDART_INF_F`: the start of a maximum) and `quiet_NaN()`,
    which the reader does not evaluate (a NaN is no real number), and `std::exp` (= `expf`);
  - a branch on a float is decided only where the reals decide it: `v == 0` (also `!=`, `<`, `<=`,
    `>`, `>=`, with the 0 on either side) for a `v` that is positive by its shape (`_positive`: an
    exponential, a sum or product of such, a maximum of such from a positive start). The arm the reals
    do not take is not read at all, so what it stores (a NaN) is not either. A `v` that is not positive
    by its shape refuses. That a float sum of positive numbers is positive holds over the reals; a
    float that underflows to 0 is outside them, as overflow is (docs/verification-boundaries.md).
* Several GPUs (docs/multi-gpu.md). `// lemma: ranks tp 2` (one or two mesh
  axes) says every rank runs the launches; the rank's coordinates are the
  variables u0, u1, and a launch is read once for a rank that stands for all
  of them. `// lemma: split NAME AXIS MESHAXIS` gives each rank its block of an
  input or output along an axis; an input not split is whole on every rank.
  `// lemma: rank r` makes the parameter `int r` the rank's coordinate. Memory
  a launch writes is the rank's own: its tensor has the rank's coordinates as
  leading axes. `// lemma: peer p part tp=(tp+1)%2` makes `const float* p` the
  buffer `part` on another rank, and `// lemma: peers parts part tp` makes
  `const float* const* parts` a table, `parts[v]` being `part` on rank v
  along tp. Peer memory is read, never written, and only memory an earlier
  launch wrote; a launch does not write what it reads on another rank. The
  launcher runs the launches in order on every rank and synchronizes the
  ranks around a launch that reads peer memory. Updates in place and loops
  that carry floats are not read on several ranks yet.
* Private memory without a shape line gets the layout its value uses: if the
  stored value takes the index apart as `i / 12` and `i % 12`, those are its
  axes.

What makes the reading sound:

* The runtime gives every buffer its own storage, so two names never alias.
  The one exception is declared: an output that is an input updated in place
  is that input's storage, and the text has no other name for it.
* A store defines a tensor only if its executions and the elements they write
  correspond one to one: the index is a row-major position of the variables
  that tell the executions apart. Each element then has exactly one writer.
  An output is written once, whole, by one store. An output that is an input
  updated in place is whole by its definition: the stored row where the row
  index is the position, the input everywhere else. Or, where one store rewrites
  the whole input and every load of it in the phase is of an element that the
  same execution stores (the same loops and branches, the index one of those the
  store was made of, the load before the store), the stored value: no thread
  reads what another writes, so each element is read, once, before it is
  overwritten (`owned`, `rewrite`). A kernel read lane by lane (`_Warps`) holds
  no load back for this: `_Warps.in_place` checks each lane's loads and stores
  of the buffer in order, and a lane reads only elements it stores, before its
  first store.
* `__syncthreads()` splits a kernel into phases, and it must be reached by
  every thread: at the top level of the kernel, outside branches, or at the
  top level of the body of a loop over tiles. A value is read only from a
  phase before the one that wrote it; a phase that reads and writes the same
  stretch of a buffer is refused. A barrier holds back the threads of one
  block only: in a launch of several blocks, memory that is not `__shared__`
  is not written after an earlier phase read it, nor written by two phases.
  In a loop over tiles every iteration has
  its own copy of the `__shared__` memory the loop stores, as every block
  has: an iteration reads what the same iteration stored, which the barrier
  at the end of the body makes true, and nothing reads it after the loop. Between blocks
  nothing orders a launch's stores, so with more than one block a launch
  does not read what it writes, except in `__shared__` memory, which no
  other block can reach, and in an input updated in place that each execution
  reads only where it stores it (`owned`, above).
* A loop read once for any value of its counter stands for iterations that
  do not depend on each other. For a loop over a thread's own array that
  means: the counters of the loops name every element exactly once, the loop
  reads no array that it writes, and it assigns nothing else declared
  outside it. A loop that does not meet this is executed iteration by
  iteration, or refused if it is long.
* A float carried through a loop belongs to its thread: nothing else can read
  or change it, so what an iteration finds in it is what the iteration before
  left, and what the first finds is what it held before the loop. The loop is
  read once, for an iteration that stands for all of them, with the float's
  value on entry as an unknown: what the body makes of it is the step of the
  recurrence. Every thread that reaches the loop runs all its iterations (the
  bounds are constants), and nothing else is carried: an integer, a pointer
  or a thread's own array changed in the body is refused, a float is assigned
  only where every iteration assigns it, and memory the loop stores is not
  read in the same phase, as everywhere.
* Every load is shown in bounds by interval arithmetic, for every thread,
  whether or not its value is used, and no index arithmetic overflows.
* Integers are natural numbers, but for the ints that may be negative (above),
  which are never made unsigned: that is why unsigned wrap-around cannot occur.
* Every cell of the memory a struct is read from or written to holds a float:
  an element of a float32 buffer, or a cell of a struct or float array of the
  thread's own. A struct's value is therefore the floats in its cells in
  layout order, whatever its fields are declared as, and a copy moves them
  bit for bit: 16 bytes moved as an int4 are four floats unchanged. What is
  refused is to give an integer's meaning to a float's bits, or a float's to
  an integer's: an int field is never read as a number and never assigned,
  and an int buffer is never read as a struct. A cell read before it is
  written is refused.
* Several cells stored at once into a buffer are one store with one more
  variable, the lane, below their number: the element is the first cell's
  plus the lane, the value is `select(lane == 0, v0, select(lane == 1, v1,
  ...))`. It is then held to everything a store is held to: its executions,
  lanes included, write each element once.
* Stores made inside a call are put right at the end of the phase when they are not
  a one-to-one position as they stand (`regroup`): the variables they take apart are
  read as digits, and the stores of one thread to one buffer a fixed step apart are one
  store with one more variable, the lane, as above. A store is held back only by
  its own index and domain, so the result is held to everything a store is held to,
  and what is refused is refused as before. A call whose body has a loop that strides
  from `threadIdx.x` is entered after the thread's position is split into block and
  lane (`inline`): the split cannot be made inside a call, where the caller's values
  would keep the variables it replaces.
* `__restrict__` on a `__device__` function's pointer parameters is read as if it
  were not written, which is what the function computes if the promise holds, and
  so it is checked at every call (`_restrict_arguments`): each such pointer is into a
  buffer of the kernel, and no buffer is reached by two pointer parameters when one is
  `__restrict__` and one is not `const`, since only a parameter that is not const can write.
  Where that fails C++ leaves the call undefined, and NVRTC may move a load past a store
  (tests/test_vllm_rotary_reader.py holds the PTX).
* A pointer is compared with `nullptr` only, so the condition is decided: the literal
  `nullptr` is null, and a place the reader holds (a buffer of the kernel, a thread's own
  array, such a place and an offset) never is. Two places are not compared, and a null
  pointer is not read through or moved. `int a;` followed by `a = e;` is read as
  `int a = e;`; an int that is read before it is assigned is refused.
* A value of a type aligned to more than four bytes (float2: 8, int4 and
  `alignas(16)` structs: 16) is used only at an address the alignment
  divides: C++ leaves anything else undefined, and the GPU stops a launch
  that loads 16 bytes at once from another address. A buffer starts at a
  multiple of 16 bytes (`gpu._Packed` places them so), so the offset decides,
  and each of its terms must be a multiple for every thread. A struct of the
  thread's own lies where its declaration says. `__shared__` memory and
  several GPUs are not read this way.
* `__ldg` loads through a cache that a store of the same launch may not
  reach, so the buffer it reads is one that no phase of the launch writes,
  before or after; memory an earlier launch wrote is as good as an input.
* A reference parameter is bound to a struct of the thread's own, never to a
  buffer, and the callee's reads and writes go to that struct, so two
  references to one struct see each other's writes as in C++. Nothing else
  can hold a reference, and a pointer to a thread's struct is a place in it,
  checked against its end wherever it is used. It does not outlive what it
  points at: a pointer variable points at a struct or an array of the
  thread's own only from its declaration on, so at one declared before it,
  in its own scope or one around it; and a function returns no pointer to
  a parameter, a local or a temporary of its own (`inline`).
* C++14 does not order the operands of an expression, and a function called
  from one runs before or after the others. The statements are read in
  order and each expression from left to right, which is one of the orders
  C++ allows; it is the only result where no other order gives another.
  Reading a buffer, a local or a thread's own memory changes nothing, and a
  store into a buffer is not read in its phase. What is left is a call that
  writes a struct or an array of its caller's: within one full expression
  nothing else reads or writes that struct or array, or the text is refused
  (`access`). A call that is a statement of its own has nothing beside it
  but its arguments, which C++ evaluates first. Where C++ may evaluate a
  call never or many times (an arm of `?:`, the right side of `&&` or `||`,
  a loop's condition or increment), it is read as a value: it stores
  nothing and writes nothing of its caller's.
* A loop that stores nothing and accumulates may stride from the thread's own lane up to a
  constant, `for (int i = threadIdx.x; i < 8; i += blockDim.x)` (the block a constant that divides
  its trips alike for every lane, `lane_start`): lane l adds the terms l, l + b, l + 2b, ... of the
  same loop, a sum over the iterations that is the lane's own. In a function that is given the
  lane and the block as arguments it is read the same way.
* A call made from a loop may write an array of its caller's (`put(acc, v)` with `a[0] += v` in the
  callee, `acc` a `float acc[1]` of the thread): it writes where the same statement written in
  the loop would, so `+=` adds a term for each iteration of a loop read as a sum. A call from a loop over tiles (one with `__syncthreads()` in its body) that writes the caller's
  array is refused, as it was before calls from loops were read, with the message of an array written
  outside straight-line code or a loop short enough to unroll.
* A `return` in a `__device__` function ends the call from a branch that every thread takes (a
  condition decided alike for all, such as the alignment test below); the rest of the function is
  then not read, as no thread runs it. A return from a branch that only some threads take is
  refused.
* Alignment. `reinterpret_cast<uintptr_t>(p)` of a buffer pointer (`clang`: addresses) is read only
  through `x & m` for a constant m of at most 15: the launcher puts every buffer on 16 bytes
  (`gpu.ALIGNMENT`, checked at every launch), so the address of element e of a buffer is 4 e bytes more than a multiple of
  16, and `Plan.alignment` records that the plan used it, which the launcher then refuses to run
  without. The path a kernel takes when the address is not aligned is then not taken, and not read.
  An address on several GPUs, in shared or thread-own memory, or of anything not a float, int or
  struct of them is refused.
* Block reductions. `cub::BlockReduce<float, N>(storage).Reduce(v, cuda::std::plus<>{}, n)` is the
  sum of v over the threads of the block, in the first thread of the block (`warp.Reduced`): the
  one use of the library that is read (`reduce`, which has what is assumed of it, from CUB 200802's
  headers and PTX). The sum is read as a `Sum` over the lanes of the block, with the reals adding
  in any order. It is read where every thread arrives at the call, at the top level, with the
  storage `__shared__ typename BlockReduce::TempStorage` that the one call uses, for a block that
  is the count n it is given, and for no other class, method or operator of CUB. Its value is
  defined in thread 0 only: it is kept in a local and read where the thread is the first of its block
  (`if (threadIdx.x == 0) { s = f(v); }`), and refused anywhere a thread other than the first
  could read it: in arithmetic that every thread does, in a condition, as a struct field, or
  returned from a helper.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re

import numpy as np

from . import clang, core, cuda, devices, ipoly, library_macros, warp
from .clang import Node, Reject
from .core import Add, Const, Def, Expr, Fn, IBin, IConst, IRead, IVar, Mul, Neg, Program, Read, Select, Sum

INT_MAX = 2 ** 31 - 1
ALIGNED = 16                # the alignment, in bytes, that the launcher gives every buffer it passes a kernel (`gpu.py`)
UNROLL = 64                 # the longest loop executed iteration by iteration
SHORT = 16                 # the longest loop that `lift(unroll=True)` reads iteration by iteration
STEPS = 200_000             # statements executed per launch, unrolled loops included


@dataclass
class Region:
    """A stretch of a buffer that one definition fills."""
    lo: int
    hi: int
    name: str                      # the tensor in the lifted program
    shape: tuple[int, ...]
    launch: int
    # On several GPUs, a split input: (axis, rank variable, block length). Element i of the
    # rank's memory is the input at u * block + i along that axis.
    view: tuple | None = None


@dataclass
class Buffer:
    name: str
    kind: str                      # 'real' or 'index'
    size: int | None               # None: private memory, as large as what is written to it
    regions: list[Region] = field(default_factory=list)
    shared: bool = False
    written: int | None = None     # the last launch that stored into it
    per_block: int = 0             # shared memory: the length of one block's copy
    iterations: int = 0            # shared memory a loop with barriers rewrites: that loop's trip count
    loop: str | None = None        # ... and its counter, which is one more axis of the memory


@dataclass(frozen=True)
class Launch:
    kernel: str
    grid: int                      # the number of blocks, whatever its dimensions (the product of grid_dims)
    block: int                     # the threads of a block, likewise
    args: tuple                    # for each parameter the buffer bound to it, or the number an `int` size is
    # The dimensions the launch line wrote (`clang.launch_dims`) when it wrote `dim3(x, y[, z])`; empty
    # for a number, a one-dimensional launch. The launcher launches with them, and the reader read a
    # kernel that uses only the ones stated (a block of `dim3(32, 4)` is not a block of 128).
    grid_dims: tuple = ()
    block_dims: tuple = ()


@dataclass
class Plan:
    """How to run the candidate: its launches, and the memory it writes."""
    launches: tuple[Launch, ...]
    buffers: dict[str, int]        # every buffer a launch writes -> its length
    updates: dict = field(default_factory=dict)   # output -> the input whose memory it is, updated in place
    # every buffer a launch is passed -> the type its elements are stored as: "float", "half",
    # "bfloat16", "double" or "int". The proof reads them all as reals (or indices); the
    # launcher needs the bytes.
    elements: dict = field(default_factory=dict)
    # Several GPUs: ((mesh axis, count), ...), and buffer -> (axis, mesh axis) for the split
    # inputs and outputs. A launch's args then also hold ("rank", mesh axis) for a rank
    # parameter and ("peer", buffer, parameter) for a peer pointer or table. `peers` gives,
    # for each such parameter, the rank it points at: the coordinates as index expressions of
    # the rank variables u0, u1 (`evaluate`), or for a table the position of its mesh axis.
    # A plan with ranks runs only on a launcher for several GPUs.
    ranks: tuple = ()
    splits: dict = field(default_factory=dict)
    peers: dict = field(default_factory=dict)
    # What the reading took the compiler's types to be, as `static_assert` lines: the size
    # and alignment of every struct whose layout it used. The launcher has NVRTC compile them
    # with the text (`gpu.agreed`), so a kernel whose types the reader misjudged is not built.
    assumes: tuple = ()
    # The address of every buffer the launcher passes is a multiple of this many bytes, which the
    # reading used (`addr & 15`, where addr is a pointer's address): the launcher checks it at every launch.
    alignment: int = 1


@dataclass(frozen=True)
class _Pointer:
    buffer: str
    offset: dict                   # an ipoly polynomial
    const: bool
    rank: tuple | None = None      # on several GPUs, a peer pointer: the coordinates of the rank it reads


@dataclass
class _Store:
    buffer: str
    index: dict
    value: Expr
    domain: tuple[tuple[str, int], ...]
    deep: bool = False             # made inside a call: `regroup` may take its variables apart at the end of the phase
    parts: tuple = ()              # for a store `regroup` made of several: the index of each of them
    lane: str | None = None        # ... and the variable that tells them apart, the last of its domain


@dataclass
class _Read:
    """A load of an input that an update line says is updated in place, made in a phase that may
    store into it: held back until the phase ends, when `owned` decides whether the thread that
    reads the element is the one that overwrites it. `flat` is its place in the buffer, `lo` and
    `hi` the interval it reaches."""
    buffer: str
    flat: dict
    domain: tuple[tuple[str, int], ...]
    lo: int
    hi: int


@dataclass(frozen=True)
class _Table:
    """A table of peer pointers: entry v points at `buffer` on the rank whose coordinate along
    mesh axis `axis` (its position among the rank variables) is v, and whose other
    coordinates are this rank's."""
    buffer: str
    axis: int


@dataclass
class _Frame:
    kind: str                      # 'top', 'sum', 'domain' or 'each'
    local: set = field(default_factory=set)
    deltas: dict = field(default_factory=dict)
    counter: str | None = None     # 'each': the variable that stands for the loop's counter
    adds: dict = field(default_factory=dict)     # 'sum': array -> what the loop adds to its elements
    carried: set = field(default_factory=set)    # 'domain': the floats this loop carries between its iterations
    reads: set = field(default_factory=set)      # arrays declared outside that the loop has read
    writes: set = field(default_factory=set)     # ... and that it has written
    tiles: bool = False                          # 'sum': a loop with barriers in it, read once for all its tiles


class _Array(list):
    """A thread's own array. Its elements are held one by one, as written at constant
    positions; or, once a loop has written every element at its counter, as the single
    expression `each` for the element at position `at`.

    `uid` names the array whichever object holds its elements at the moment (a change of
    variables copies what the thread holds). `home` is the number of loops, branches and
    calls that were open where it was declared: the ones opened since are those that can
    run a statement on it more than once."""

    def __init__(self, elements, uid: int, home: int, at: str | None = None, each: Expr | None = None,
                 align: int = 4):
        super().__init__(elements)
        self.uid, self.home, self.at, self.each = uid, home, at, each
        self.align = align          # in bytes: what the declaration promises about its address


@dataclass(frozen=True, eq=False)
class _Cells:
    """A place in a thread's own struct or array: element `start` of `array` and what follows.
    It is what a reference parameter is bound to, what `&v` and an array inside a struct point
    at, and where a field of a struct lies. Two of them on one array are the same memory."""
    array: _Array
    start: int


class _Record(tuple):
    """The value of a struct: what its cells hold, in order. Every cell holds a float."""


@dataclass(frozen=True)
class _Call:
    """A `__device__` function being run in place of its call (`_Kernel.inline`)."""
    name: str
    serial: int                    # which call it is, among all the launch has run
    born: int                      # how many arrays and structs the thread had declared when it was called
    alone: bool                    # the call is a statement of its own
    maybe: bool                    # C++ may evaluate it another number of times than once
    site: int = 0                  # the call of the text (`id` of its node): two calls of one function are two sites
    entry: int = 0                 # the value of `nested` at the function's own top level


@dataclass
class _Full:
    """One full expression being evaluated: a statement that assigns, declares or calls, the
    condition of a branch, the start of a loop, what a function returns. `depth` is how many
    calls were being run where it stands. For every struct and array of the thread's own
    that existed there, it holds who has read it and who has written it so far: None for
    the expression itself, or the call made from it in whose run it happened
    (`_Kernel.access`)."""
    depth: int
    reads: dict = field(default_factory=dict)
    writes: dict = field(default_factory=dict)


class _Unroll(Reject):
    """This loop is not a sum, a maximum or a loop around stores as it stands.
    If it is short it can still be executed iteration by iteration."""


class _Split(Reject):
    """A condition tests the thread's lane or its block on its own. It can be
    decided once the position is read as two variables, block and lane."""


class _Storage:
    """A `__shared__ BlockReduce<float, n>::TempStorage` of the thread's block: one reduction uses it."""

    def __init__(self, n: int):
        self.n, self.used = n, False


class _Null:
    """The value of the literal `nullptr`: no place at all."""


_NULL = _Null()


class _Mask:
    """The unsigned constant 0xffffffff: every lane of a warp, as a shuffle's mask. It is past INT_MAX, where
    an unsigned number is no natural number the way the lifter reads integers, so it is no number: it is
    bound to a parameter (`argument`) and read by a shuffle alone (`_Kernel.mask`); any other use refuses."""


_MASK = _Mask()


class _Moved:
    """A null pointer that `p += n` moved: C++ leaves `nullptr + n` undefined, and NVRTC adds the number. It
    points at nothing the lifter knows, and nothing may read it, compare it or call with it: only another
    `+=` moves it on (`assign`)."""


_MOVED = _Moved()


@dataclass(frozen=True)
class _Address:
    """`reinterpret_cast<uintptr_t>(p)` for a pointer p into one of the kernel's buffers: the place p is at.
    Its only use is `a & (2^m - 1)` (`_Kernel.masked`)."""
    where: _Pointer


_TYPE_NAMES = {"uint": "unsigned int, unsigned long or unsigned long long", "narrow": "a narrow integer", "bool": "bool", "long": "long"}


def _not_minus_one(e: Node) -> str | None:
    """None if `e` is the number -1 in the one spelling that is read: the unary minus of the literal 1 (an
    int or a long, a float or a double), carried to float by C's conversions alone (`convert`: the implicit
    int-to-float one of `-1 * INF`, or a cast to int, long or float, which keep -1 as it is). Else why not,
    naming the part. Every other type does something else to -1: `(unsigned)-1` is 4294967295 (and times
    infinity, +infinity on the GPU: `mov.f32 0f7F800000`), `(bool)-1` is 1, `(unsigned short)-1` 65535,
    `(char)-1` is -1 or 255 as the compiler chooses, `(unsigned)(-1.0f)` is 0 or undefined."""
    kept = ("int", "long", "float")
    n = e
    while n.op == "convert":
        for part in (n, n.kids[0]):
            if part.type not in kept:
                return f"the factor goes through a conversion to or from {_TYPE_NAMES.get(part.type, part.type)}"
        n = n.kids[0]
    if n.op != "unary" or n.value != "-":
        return "the factor is not the unary minus of the literal 1"
    lit = n.kids[0]
    if lit.op not in ("int", "float") or lit.value != 1:
        return "the factor is not the unary minus of the literal 1"
    if n.type not in kept or lit.type not in kept:
        return f"the literal 1 is of type {_TYPE_NAMES.get(lit.type, lit.type)}, which is not a signed type"
    return None


_POISON = object()
_UNSET = object()
_MARK = "%carried#"         # while a loop that carries floats is read: what one held on entry to the iteration
_PLACE = "%place"           # ... and the thread's place among the threads that reach the loop


def _unmark(x: Expr, values: dict) -> Expr:
    """`x` with each mark in `values` replaced by its value."""
    if isinstance(x, Read):
        return values.get(x.tensor, x)
    if isinstance(x, (Const, core.Prev)):
        return x
    if isinstance(x, (Add, Mul)):
        return type(x)(_unmark(x.a, values), _unmark(x.b, values))
    if isinstance(x, Neg):
        return Neg(_unmark(x.a, values))
    if isinstance(x, Fn):
        return Fn(x.name, _unmark(x.a, values))
    if isinstance(x, core.Reduction):
        return type(x)(x.var, x.size, _unmark(x.body, values), _unmark(x.init, values))
    if isinstance(x, Select):
        return Select(x.i, x.j, _unmark(x.a, values), _unmark(x.b, values))
    raise TypeError(x)


def _MARKED(x: Expr) -> bool:
    return any(name.startswith(_MARK) for name in core.reads_of(x))


def _sub(p: dict, q: dict, who: str) -> dict:
    out = dict(p)
    for m, c in q.items():
        if out.get(m, 0) < c:
            raise Reject(f"{who}: a subtraction may go below zero")
        out[m] -= c
        if not out[m]:
            del out[m]
    return out


# The types of the values `_Kernel.enumerated` runs with integer arithmetic.
_ENUMERABLE = ("int", "long", "uint", "bool")


class _Signed:
    """An integer that may be negative: `pos - neg`, each a polynomial of natural numbers, with no
    monomial in both. It is the value of a subtraction that may go below zero (`h + 1 - 3`),
    and it lives only in local variables, in sums, differences and products, and in comparisons
    (`a - b < c - d` is `a + d < c + b`, which is natural on both sides) and in the branches
    `enumerated` reads. Every other use meets a refusal: it is no dict, and any attempt to
    take it for one raises `Reject`."""
    __slots__ = ("pos", "neg")

    def __init__(self, pos: dict, neg: dict):
        self.pos, self.neg = pos, neg

    def _no(self, *a, **k):
        raise Reject("a subtraction may go below zero, and an integer that does is used only in sums, "
                     "differences, products and comparisons with other integers, and in branches on it")

    __iter__ = __len__ = __getitem__ = __contains__ = __bool__ = get = items = keys = values = copy = _no


def _signed(pos: dict, neg: dict):
    """pos - neg, as a natural polynomial if it cannot be negative, else a `_Signed` with no
    monomial on both sides."""
    pos, neg = dict(pos), dict(neg)
    for m in [m for m in pos if m in neg]:
        d = pos[m] - neg[m]
        del pos[m], neg[m]
        if d > 0:
            pos[m] = d
        elif d < 0:
            neg[m] = -d
    return pos if not neg else _Signed(pos, neg)


def _parts(x) -> tuple[dict, dict]:
    return (x.pos, x.neg) if isinstance(x, _Signed) else (x, {})


def _constant(p: dict) -> int | None:
    if isinstance(p, _Signed):
        return None             # a constant that is not a natural number is no constant of any caller's
    if not p:
        return 0
    return p[()] if set(p) == {()} else None


def _tidy(x: Expr, ranges: dict, bounds: dict, who: str) -> Expr:
    """Rewrite every index expression in canonical form, using the ranges in scope."""
    ranges = dict(ranges)

    def canon(i):
        return ipoly.canon(i, lambda e: cuda._hi(e, ranges, bounds, who))

    def g(x):
        if isinstance(x, Const):
            return x
        if isinstance(x, Read):
            return Read(x.tensor, tuple(canon(i) for i in x.idx))
        if isinstance(x, (Add, Mul)):
            return type(x)(g(x.a), g(x.b))
        if isinstance(x, Neg):
            return Neg(g(x.a))
        if isinstance(x, Fn):
            return Fn(x.name, g(x.a))
        if isinstance(x, core.Reduction):
            init = g(x.init)
            size = core.map_size(x.size, canon)
            # over a varying number of terms the variable stays below the largest size
            ranges[x.var] = size if isinstance(size, int) else max(1, cuda._hi(size, ranges, bounds, who))
            body = g(x.body)
            del ranges[x.var]
            return type(x)(x.var, size, body, init)
        if isinstance(x, Select):
            return Select(canon(x.i), canon(x.j), g(x.a), g(x.b))
        if isinstance(x, core.Prev):
            return core.Prev(tuple(canon(i) for i in x.idx))
        raise TypeError(x)

    return g(x)


def _digits(d: Def) -> tuple[int, ...] | None:
    """A shape for a flat tensor whose value takes its own index apart: if the value
    mentions i / 768, i / 12 % 64 and i % 12, the index has the digits of shape
    (n / 768, 64, 12). Any shape of the right size is a correct layout; this one
    makes the digits the tensor's axes."""
    v, n = d.vars[0], d.shape[0]
    strides: set[int] = set()

    def gi(i):
        if isinstance(i, IBin):
            if i.op in ("//", "%") and isinstance(i.b, IConst) and i.b.value > 1:
                if i.a == IVar(v):
                    strides.add(i.b.value)
                elif (i.op == "%" and isinstance(i.a, IBin) and i.a.op == "//" and i.a.a == IVar(v)
                      and isinstance(i.a.b, IConst)):
                    strides.add(i.a.b.value)
                    strides.add(i.a.b.value * i.b.value)
            gi(i.a), gi(i.b)
        elif isinstance(i, IRead):
            for x in i.idx:
                gi(x)

    core.map_index(d.body, lambda i: (gi(i), i)[1])
    cuts = sorted((s for s in strides if s < n), reverse=True)
    if not cuts or n % cuts[0] or any(a % b for a, b in zip(cuts, cuts[1:])):
        return None
    cuts = cuts[:3]                     # at most four axes
    shape = (n // cuts[0], *(a // b for a, b in zip(cuts, cuts[1:])), cuts[-1])
    return shape if len(shape) > 1 else None


class _Lift:
    def __init__(self, unit: clang.Unit, spec: Program, unroll: bool = False):
        self.unit, self.spec = unit, spec
        self.unroll = unroll        # read a short loop that only accumulates iteration by iteration (`SHORT`)
        self.buffers: dict[str, Buffer] = {}
        self.elements: dict[str, str] = {}      # buffer -> its element type, as every launch declares it
        self.bounds = {i.name: i.bound for i in spec.inputs}
        self.out_shapes = {d.name: d.shape for d in spec.defs if d.name in spec.outputs}
        self.defs: list[Def] = []
        self.taken = {i.name for i in spec.inputs} | set(spec.outputs) | set(cuda.RESERVED)
        self.counter = 0
        self.folds: dict = {}                   # the expressions folds have been turned into (`warp.realize`)
        self.layouts: set[str] = set()          # the structs whose size or alignment a launch used
        self.reduced = False                    # whether a launch reduces over a block with CUB (`_Kernel.reduce`)
        self.alignment = 1                      # the largest alignment of a buffer's address that a launch used (`masked`)
        self.accessors: dict[str, int] = {}     # the tensor accessor classes a kernel takes -> the ints after their pointer
        self.unit_splits = dict(unit.splits)
        for i in spec.inputs:
            n = core._size(i.shape)
            self.buffers[i.name] = Buffer(i.name, i.kind, n, [Region(0, n, i.name, i.shape, -1)])
        # The sizes the text names, as the numbers they are in this call. From here on the
        # text is read as if it had those numbers written in it.
        self.sizes: dict[str, int] = {}
        shapes = {i.name: i.shape for i in spec.inputs}
        for name, (source, axis) in unit.sizes.items():
            if source not in shapes or axis >= len(shapes[source]):
                raise Reject(f"size {name}: {source} is not an input with an axis {axis}")
            if name in self.taken:
                raise Reject(f"size {name} takes the name of a buffer")
            self.sizes[name] = shapes[source][axis]
        self.shapes = {name: tuple(clang.size_value(n, self.sizes, f"shape of {name}") for n in written)
                       for name, written in unit.shapes.items()}
        # Inputs that an output is, updated in place: input -> output.
        self.updates: dict[str, str] = {}
        kinds = {i.name: i.kind for i in spec.inputs}
        for out, source in unit.updates.items():
            if out not in self.out_shapes or kinds.get(source) != "real" or shapes[source] != self.out_shapes[out]:
                raise Reject(f"update {out} {source}: {out} is an output and {source} a real input of the same shape")
            if not shapes[source]:
                raise Reject(f"update {out} {source}: {source} has no rows")
            self.updates[source] = out
        self.ranks(unit, shapes, kinds)

    def ranks(self, unit: clang.Unit, shapes: dict, kinds: dict):
        """Several GPUs (docs/multi-gpu.md). Every rank runs the launches; its coordinate along
        mesh axis k is the variable u<k>, below that axis's count. A buffer exists on every
        rank: a split input holds the rank's block of the input, every other input the whole
        of it, and memory a launch writes is the rank's own, a tensor with the rank's
        coordinates as its leading axes."""
        self.mesh = tuple(unit.ranks)
        self.rank_vars = {axis: f"u{k}" for k, (axis, _) in enumerate(self.mesh)}
        self.rank_ranges = {f"u{k}": n for k, (_, n) in enumerate(self.mesh)}
        self.rank_params = dict(unit.rank_params)
        self.held = dict(self.out_shapes)     # an output's shape on one rank
        self.splits: dict[str, tuple[int, str, int]] = {}    # tensor -> (axis, rank variable, block length)
        self.peers: dict[str, tuple[str, tuple]] = {}        # kernel parameter -> (buffer, the rank's coordinates)
        if not self.mesh:
            return
        if self.updates:
            raise Reject("an update in place on several GPUs is not read yet")
        if any(name in self.taken for name in self.rank_ranges):
            raise Reject("a tensor of the spec is named like a rank variable (u0, u1)")
        counts = dict(self.mesh)
        for name, (axis, mesh_axis) in unit.splits.items():
            shape = shapes.get(name, self.out_shapes.get(name))
            if shape is None or kinds.get(name, "real") != "real":
                raise Reject(f"split {name}: not a real input or an output of the spec")
            if axis >= len(shape) or shape[axis] % counts[mesh_axis]:
                raise Reject(f"split {name} {axis} {mesh_axis}: {name} has no axis {axis} of a multiple of "
                             f"{counts[mesh_axis]} elements")
            block = shape[axis] // counts[mesh_axis]
            u = self.rank_vars[mesh_axis]
            self.splits[name] = (axis, u, block)
            local = shape[:axis] + (block,) + shape[axis + 1:]
            if name in self.out_shapes:
                self.held[name] = local
            else:
                n = core._size(local)
                self.buffers[name] = Buffer(name, "real", n, [Region(0, n, name, local, -1, (axis, u, block))])
        for param, (buffer, written) in unit.peers.items():
            if isinstance(written, str):            # a table, along one mesh axis
                self.peers[param] = (buffer, list(self.rank_vars).index(written))
                continue
            coords = tuple(_rank_expr(written[axis], self.rank_vars, f"peer {param}") if axis in written else IVar(u)
                           for axis, u in self.rank_vars.items())
            # every rank names a rank that exists: checked rank by rank
            for at in np.ndindex(*(n for _, n in self.mesh)):
                values = dict(zip(self.rank_vars.values(), at))
                for (axis, n), c in zip(self.mesh, coords):
                    v = evaluate(c, values)
                    if not 0 <= v < n:
                        raise Reject(f"peer {param}: the rank at {dict(zip(counts, at))} names {axis} = {v}, "
                                     f"outside 0 .. {n - 1}")
            self.peers[param] = (buffer, coords)

    def fresh(self) -> str:
        self.counter += 1
        return f"q{self.counter}"

    def name(self, buf: Buffer) -> str:
        """A name for the tensor a store defines."""
        if buf.name in self.out_shapes:
            return buf.name
        base = buf.name.split("@")[0]
        name, k = base, 1
        while name in self.taken:
            k += 1
            name = f"{base}_{k}"
        self.taken.add(name)
        return name

    def private(self, base: str) -> str:
        """A name for a tensor that no buffer holds: a float carried through a loop."""
        name, k = base, 1
        while name in self.taken or name in self.buffers:
            k += 1
            name = f"{base}_{k}"
        self.taken.add(name)
        return name

    def run(self) -> tuple[Program, Plan]:
        if not self.unit.launches:
            raise Reject("no `// lemma: launch KERNEL grid G block B` line")
        launches = []
        for k, (kernel, grid, block) in enumerate(self.unit.launches):
            fn = self.unit.functions.get(kernel)
            if fn is None or fn.value[0] != "global":
                raise Reject(f"launch of {kernel}: no such `__global__` function")
            gdims = clang.launch_dims(grid, self.sizes, f"launch of {kernel}")
            bdims = clang.launch_dims(block, self.sizes, f"launch of {kernel}")
            grid, block = math.prod(gdims), math.prod(bdims)
            # what CUDA launches: at most 1024 threads a block, of at most 1024 x 1024 x 64, and a grid
            # of at most 2^31 - 1 x 65535 x 65535 blocks
            if (not 1 <= block <= 1024 or grid < 1 or grid * block > INT_MAX or any(
                    d > m for d, m in zip(bdims, (1024, 1024, 64))) or any(
                    d > m for d, m in zip(gdims, (INT_MAX, 65535, 65535)))):
                raise Reject(f"launch of {kernel}: grid {grid} block {block} is not a launch geometry")
            _states(self.unit, fn, gdims, bdims)
            if _shuffles(self.unit, fn):
                thread = _Warps(self, fn, grid, block, k, (gdims, bdims)).run()
            else:
                thread = _Kernel(self, fn, grid, block, k, dims=(gdims, bdims))
                thread.run()
            launches.append(Launch(kernel, grid, block, thread.args, gdims * (len(gdims) > 1), bdims * (len(bdims) > 1)))
        updated = {out: source for source, out in self.updates.items()}
        for name in self.spec.outputs:
            buf = self.buffers.get(updated.get(name, name))
            size = core._size(self.held[name])
            if buf is None or [(r.lo, r.hi) for r in buf.regions] != [(0, size)] or buf.regions[0].name != name:
                raise Reject(f"no launch computes all of {name}")
        inputs = {i.name for i in self.spec.inputs}
        written = {b.name: b.size if b.size is not None else max((r.hi for r in b.regions), default=1)
                   for b in self.buffers.values() if b.name not in inputs and not b.shared}
        for d in self.defs:
            if _MARKED(d.body):         # cannot happen: a mark is replaced where its loop ends
                raise Reject(f"{d.name} reads a value carried through a loop outside that loop")
        defs, extra = self.over_ranks(self.defs) if self.mesh else (self.defs, [])
        prog = Program(list(self.spec.inputs), defs, list(self.spec.outputs) + extra)
        plan = Plan(tuple(launches), written, updated, dict(self.elements), self.mesh,
                    dict(self.unit_splits) if self.mesh else {}, dict(self.peers), self.assumptions(), self.alignment)
        return core.normalize(prog), plan

    def assumptions(self) -> tuple:
        """`Plan.assumes`: every struct a launch used, and the structs inside them, has the
        size its cells add up to and the alignment the reader took; and `long` is 64 bits
        wide, if the text has a value of that type, an `unsigned long` or a pointer to
        either, whatever it is spelled through (`clang.Unit.plain_long`)."""
        records, names, todo = self.unit.records, [], sorted(self.layouts)
        while todo:
            name = todo.pop()
            if name not in names:
                names.append(name)
                todo += [m[1] for m in (re.match(r"struct (\w+)", t) for _, t, _ in records[name].fields) if m]
        extra = [f'static_assert(sizeof({c}) == {(8 + 4 * n + 7) // 8 * 8} && alignof({c}) == 8, '
                 f'"lemma: the layout of {c}");' for c, n in sorted(self.accessors.items())]
        # A function called with an argument converted between integer types: its name is of that one function
        # (taking its address is ill-formed for a name of several, and for a template: not read this way).
        extra += [f'static_assert(sizeof(&{f}) > 0, "lemma: {f} is one function");'
                  for f in sorted(self.unit.converted - self.unit.templated)]
        if self.reduced:
            # the reading of `BlockReduce` is of this version of CUB, which NVRTC is made to confirm
            extra.append(f'static_assert(CUB_VERSION == {library_macros.VERSION}, "lemma: the CUB that the block reduction was read from");')
        if self.alignment > 1:
            # an address was read as the number of a 64-bit pointer: `unsigned long long` holds all of it
            extra.append('static_assert(sizeof(void*) == 8 && sizeof(unsigned long long) == 8, '
                         '"lemma: a pointer is 64 bits");')
        if self.unit.plain_long:
            # `long` was read as `long long`. Where it is 32 bits, a negative one compared with an
            # unsigned int wraps around, and one that holds more than an int does not exist.
            extra.append('static_assert(sizeof(long) == 8, "lemma: long is 64 bits");')
        if not names:
            return tuple(extra)
        lines = ['static_assert(sizeof(float) == 4 && sizeof(int) == 4 && sizeof(unsigned int) == 4, '
                 '"lemma: a cell is four bytes");']
        for name in sorted(names):
            r = records[name]
            lines.append(f'static_assert(sizeof({name}) == {4 * len(r.cells)} && alignof({name}) == {r.align}, '
                         f'"lemma: the layout of {name}");')
        return tuple(lines + extra)

    def over_ranks(self, defs: list[Def]) -> tuple[list[Def], list[str]]:
        """Every definition a launch made has the rank's coordinates as its leading axes.
        Keep those it depends on; then make the spec's outputs of the ranks' memory.

        A split output is put together from the ranks' blocks, the block along the split axis
        named by the position along it. An output that is not split, every rank holds whole:
        it is read on rank 0, and where it depends on the rank, every rank's copy is one more
        output, `<output>__on_devices[coordinates, index]`, which the claim says is the spec's
        output (devices.widen). A split output is held so along the other mesh axis."""
        names = list(self.rank_vars.values())
        k = len(names)
        kept: dict[str, list[str]] = {}       # tensor -> the rank variables it keeps, in order
        # what a rank holds of an output is a tensor of its own; the output is made of those
        mine = {o: self.private(f"{o}_on_rank") for o in self.spec.outputs}

        def drop(r: Read):
            if r.tensor not in kept:
                return r
            return Read(mine.get(r.tensor, r.tensor),
                        tuple(i for u, i in zip(names, r.idx[:k]) if u in kept[r.tensor]) + r.idx[k:])

        out = []
        for d in defs:
            body = core.map_reads(d.body, drop, lambda r: r)
            us = [u for u in names if core.subst(body, {u: IConst(0)}) != body]
            kept[d.name] = us
            out.append(Def(mine.get(d.name, d.name), tuple(us) + d.vars[k:],
                           tuple(n for u, n in zip(names, d.shape[:k]) if u in us) + d.shape[k:], body))
        extra = []
        for o in self.spec.outputs:
            us = kept[o]
            idx = tuple(IVar(self.fresh()) for _ in self.out_shapes[o])
            coords = {u: IVar(u) for u in us}
            local = list(idx)
            if o in self.splits:
                axis, u, block = self.splits[o]
                local[axis] = IBin("%", idx[axis], IConst(block))
                if u in coords:
                    coords[u] = IBin("//", idx[axis], IConst(block))
            value = Read(mine[o], tuple(coords[u] for u in us) + tuple(local))
            rest = [u for u in us if coords[u] == IVar(u)]           # held whole along these mesh axes
            vars_ = tuple(i.name for i in idx)
            if rest:
                extra.append(o + devices.ON_DEVICES)
                out.append(Def(o + devices.ON_DEVICES, tuple(rest) + vars_,
                               tuple(self.rank_ranges[u] for u in rest) + self.out_shapes[o], value))
            out.append(Def(o, vars_, self.out_shapes[o], core.subst(value, {u: IConst(0) for u in rest})))
        return out, extra


def _shuffles(unit: clang.Unit, fn: Node) -> bool:
    """Whether the function, or one that it calls, shuffles."""
    seen, stack = set(), [fn]
    while stack:
        n = stack.pop()
        if not isinstance(n, Node):
            continue
        if n.op == "call":
            if n.value == "__shfl_xor_sync":
                return True
            if n.kids and n.kids[0].op == "user" and n.value not in seen and n.value in unit.functions:
                seen.add(n.value)
                stack.append(unit.functions[n.value])
        stack.extend(n.kids)
    return False


def _states(unit: clang.Unit, fn: Node, gdims: tuple, bdims: tuple):
    """Refuse a kernel that names a dimension its launch line does not state. A launch of
    `block 128` is a block of 128 threads in x: `threadIdx.y` would be 0 and `blockDim.y` 1, which
    is not the program of an author who launched `dim3(32, 4)` and wrote `block 128` for short. The
    kernel, and every function it calls, may use `.x`, `.y` and `.z` of `threadIdx` and `blockDim` as
    far as the block line writes dimensions, and of `blockIdx` and `gridDim` as far as the grid
    line does (`dim3(x, y)` states x and y, a number states x)."""
    seen, stack, unstated = set(), [fn], set()
    while stack:
        n = stack.pop()
        if not isinstance(n, Node):
            continue
        if n.op == "thread":
            what, axis = n.value
            if "xyz".index(axis) >= len((bdims if what in ("threadIdx", "blockDim") else gdims)):
                unstated.add(n.value)
        if n.op == "call" and n.kids and n.kids[0].op == "user" and n.value not in seen and n.value in unit.functions:
            seen.add(n.value)
            stack.append(unit.functions[n.value])
        stack.extend(n.kids)
    if unstated:
        what, axis = min(unstated, key=lambda u: ("xyz".index(u[1]), u[0]))
        block = what in ("threadIdx", "blockDim")
        n = len(bdims if block else gdims)
        raise Reject(f"{fn.value[1]}: {what}.{axis} is used, and the launch line states only the first "
                     f"{n} dimension{'s' * (n > 1)} of its {'block' if block else 'grid'}: write "
                     f"`{'block' if block else 'grid'} dim3(...)` with every dimension the kernel uses")


class _Warps:
    """A launch whose kernel shuffles (`__shfl_xor_sync`), read one lane at a time.

    The kernel is run for each of the 32 lanes of a warp, side by side (`warp.Lockstep`): the
    position of a thread is 32 * w + lane, with the lane a constant and w the warp, a variable
    over all the warps of the launch (blocks are whole warps). Every integer of a lane is then a
    number or a function of w, so its branches are decided and its loops run as they run; and a
    shuffle is where the lanes meet (`_Kernel.shuffle`). What the lanes store is put together
    here, into the stores of one thread that has a variable for the lane's place in the row."""

    def __init__(self, lift: _Lift, fn: Node, grid: int, block: int, launch: int, dims: tuple = ((), ())):
        self.L, self.fn, self.grid, self.block, self.launch = lift, fn, grid, block, launch
        who = fn.value[1]
        if block % warp.LANES:
            raise Reject(f"{who}: a kernel with warp shuffles runs blocks of whole warps (a multiple of 32 threads)")
        n = grid * block // warp.LANES
        self.ranges: dict[str, int] = {}
        self.warp: dict = {}
        if n > 1:
            name = lift.fresh()
            self.ranges[name] = n
            self.warp = {(IVar(name),): 1}
        self.numbers: dict = {}             # the nodes of the text that lanes shuffle through, numbered as they are met
        self.kernels = [_Kernel(lift, fn, grid, block, launch, lane, self, dims) for lane in range(warp.LANES)]
        self.lockstep = warp.Lockstep([k.run for k in self.kernels], self.kernels[0].fail)

    def number(self, kind: str, node: int) -> int:
        """The number of a shuffle, a call site or a loop of the text among those of its kind met so far."""
        if (kind, node) not in self.numbers:
            self.numbers[kind, node] = 1 + sum(1 for k, _ in self.numbers if k == kind)
        return self.numbers[kind, node]

    def run(self) -> _Kernel:
        self.lockstep.run()
        return self.finish()

    def finish(self) -> _Kernel:
        k0 = self.kernels[0]
        for k in self.kernels[1:]:
            if k.args != k0.args:
                k0.fail("the lanes of the warp are not given the same arguments")
        self.in_place()
        k0.stores = [s for buffer in dict.fromkeys(s.buffer for k in self.kernels for s in k.stores)
                     for s in self.stored(buffer)]
        k0.loads = [x for k in self.kernels for x in k.loads]
        for k in self.kernels[1:]:
            k0.ldg |= k.ldg
            k0.peer_reads |= k.peer_reads
        k0.finish()
        for name in k0.shared:
            del self.L.buffers[name]
        return k0

    def in_place(self):
        """A buffer that the launch updates in place is read, by each lane, only at elements that
        the same lane stores, and before its first store to the buffer. Every element is then
        stored by one lane only (checked in `together`), so no lane reads what another one
        writes, and what a lane reads it has not yet written itself: in any order the lanes
        and warps run, the launch reads the input as it was."""
        k0 = self.kernels[0]
        for name in self.L.updates:
            for lane, k in enumerate(self.kernels):
                events = [(kind, where) for kind, buffer, where in k.touched if buffer == name]
                stored = {where for kind, where in events if kind == "store"}
                first = next((i for i, (kind, _) in enumerate(events) if kind == "store"), len(events))
                for i, (kind, where) in enumerate(events):
                    if kind == "load" and (where not in stored or i > first):
                        k0.fail(f"{name} is updated in place: lane {lane} reads an element that it does not "
                                "store, or reads one after it has stored, and another lane or warp may be "
                                "writing it")

    def stored(self, buffer: str) -> list:
        """What the lanes store to one buffer, as stores of one thread. First as one store of a thread with a
        variable for the place in the row (`together`). If the lanes' values are not one formula of that place
        (each lane stores several elements, of several rows and halves of a row), then the k-th store of every
        lane is a store of its own with the variable c for the lane, and the stores of one thread a fixed step
        apart are one store with one more variable, the way `regroup` puts them (`regrouped`): every lane makes
        the same number of stores to the buffer, in the same order of the text."""
        k0 = self.kernels[0]
        every = [s for k in self.kernels for s in k.stores if s.buffer == buffer]
        try:
            return [self.together(buffer, every)]
        except Reject as first:
            why = first
        lanes = [[s for s in k.stores if s.buffer == buffer] for k in self.kernels]
        if len({len(x) for x in lanes}) != 1 or len(lanes[0]) < 2:
            raise why
        c = self.L.fresh()
        try:
            parts = [self.together(buffer, [x[k] for x in lanes], c, True) for k in range(len(lanes[0]))]
        except Reject:
            raise why from None
        domain = parts[0].domain
        if any(p.domain != domain for p in parts) or all(p.value == parts[0].value for p in parts[1:]):
            # (a lane that stores one formula to several places, whatever the place, is not put together: only
            # stores that read other elements, a digit apart, are the row's elements)
            raise why
        made = k0.regrouped(buffer, domain, parts, True)
        if made is None:
            raise why
        return [made[0]]

    def together(self, buffer: str, group: list, c: str | None = None, pieces: bool = False) -> _Store:
        """The stores of every lane to one buffer, as one store of a thread with a variable c for
        the place in the row: lane l's store is element c = its offset. The lanes' stores must
        differ only in that offset and in the columns their values read, one formula of c (a column
        that is the lane's place plus a constant is c plus that constant)."""
        k0 = self.kernels[0]
        where = buffer.split("@")[0]
        domain = group[0].domain
        positional = {m: c for m, c in group[0].index.items() if m != ()}
        n = len(group)
        if any(s.domain != domain or {m: c for m, c in s.index.items() if m != ()} != positional for s in group):
            k0.fail(f"the lanes store to {where} under different conditions or at positions that differ in more "
                    "than a constant")
        if n == 1:
            return group[0]
        group = sorted(group, key=lambda s: s.index.get((), 0))
        lo = group[0].index.get((), 0)
        if [s.index.get((), 0) for s in group] != [lo + k for k in range(n)]:
            k0.fail(f"the lanes' stores to {where} are one to one with the places of a row of {n} elements: they "
                    "skip or repeat some")
        u = warp.unify([s.value for s in group])
        found = warp.holes(u) if u is not None else None
        if u is None or isinstance(u, (warp._Hole, tuple)) or any(
                h.values != tuple(h.values[0] + k for k in range(n)) for h in found):
            k0.fail(f"the lanes' stored values to {where} are not one formula of the element's place in the row")
        if c is None:
            c = self.L.fresh()
        k0.ranges[c] = n
        if c not in k0.domain:
            k0.domain.append(c)
        # each column the value reads is the lane's place plus a constant: c, or c + that constant
        # (with several pieces of one store, the column is `c + k` in each, k = 0 too: the same shape in every piece)
        at = iter(IVar(c) if h.values[0] == 0 and not pieces else IBin("+", IVar(c), IConst(h.values[0])) for h in found)
        index = dict(positional)
        index[(IVar(c),)] = 1
        if lo:
            index[()] = lo
        return _Store(buffer, index, warp.fill_each(u, at), (*domain, (c, n)))


class _Kernel:
    """One launch, read for the thread at position g."""

    def __init__(self, lift: _Lift, fn: Node, grid: int, block: int, launch: int, lane: int | None = None,
                 warps: "_Warps | None" = None, dims: tuple = ((), ())):
        self.L, self.fn, self.grid, self.block, self.launch = lift, fn, grid, block, launch
        # the dimensions the launch line states, for the grid and for the block (`thread`)
        self.gdims, self.bdims = (dims[0] or (grid,)), (dims[1] or (block,))
        self.lane, self.warps = lane, warps     # a kernel with shuffles is read one lane at a time (`_Warps`)
        self.touched: list[tuple[str, str, frozenset]] = []     # ("load" | "store", buffer, where) in order
        self.who = fn.value[1]
        self.ranges: dict[str, int] = {}
        self.domain: list[str] = []
        self.env: dict[str, object] = {}
        self.frames = [_Frame("top")]
        self.stores: list[_Store] = []
        self.loads: list[tuple[str, int, int]] = []
        self.reads: list[_Read] = []        # loads of an input updated in place, until the phase ends (`owned`)
        self.earlier: list[tuple[str, int, int]] = []    # global memory read in the phases that have ended
        self.nested = 0             # inside a loop, a branch or a call: no barrier here
        self.uniform = True         # every thread is still running
        self.exited = False
        self.broke = False          # a `break` has run: the statements of the loop body that follow it do not
        self.breakable: list[int] = []      # for each loop read iteration by iteration that is running: its depth in frames
        self.steps = STEPS
        self.shared: list[str] = []
        self.args: tuple[str, ...] = ()
        self.calls = 0
        self.summing = 0            # loops being read as sums around the current statement
        self.phased: str | None = None      # the counter of the loop with barriers being read
        self.carrying: str | None = None    # the counter of the loop that carries floats being read
        self.places: list = []              # ... for each store made in it: its number, and the thread's place then
        self.arrays: list[_Array] = []      # every array the thread has declared, and every copy of one
        self.peer_reads: set[str] = set()   # buffers this launch reads on another rank
        self.ldg: set[str] = set()          # buffers this launch reads with __ldg: it may not write them
        self.active: list[_Call] = []       # the calls being run, outermost first
        self.finished: set[int] = set()     # the calls (by `serial`) that have returned from a branch every thread takes
        self.fulls: list[_Full] = []        # the full expressions being evaluated, outermost first
        self.serial = 0                     # calls run so far
        self.divergent = 0                  # arms of a `?:` that C++ runs for some lanes only (a float or loaded-index test)
        self.tail = False                   # the statement being read is the last one of the kernel
        self.iterating: list[tuple[int, int]] = []  # the loops being run iteration by iteration: (body, iteration)

    def fail(self, why: str):
        raise Reject(f"{self.who}: {why}")

    # -- integers ------------------------------------------------------------

    def hi(self, atom) -> int:
        return cuda._hi(atom, self.ranges, self.L.bounds, self.who)

    def upper(self, p: dict) -> int:
        return ipoly.upper(p, self.hi)

    def checked(self, p: dict) -> dict:
        if isinstance(p, _Signed):
            self.checked(p.pos), self.checked(p.neg)
            return p
        if self.upper(p) > INT_MAX:
            self.fail("integer arithmetic may overflow int")
        return p

    def variable(self, n: int) -> dict:
        """A new index variable with n values, as a polynomial."""
        if n == 1:
            return {}
        name = self.L.fresh()
        self.ranges[name] = n
        return {(IVar(name),): 1}

    def tidy(self, x: Expr) -> Expr:
        return _tidy(x, self.ranges, self.L.bounds, self.who)

    # -- the launch ----------------------------------------------------------

    def run(self):
        *params, body = self.fn.kids
        # On several GPUs, the rank's coordinates: variables that tell ranks apart, not threads.
        self.ranges.update(self.L.rank_ranges)
        # The thread's position g, and from it the lane and the block. They live with the
        # thread's variables, so whatever narrows or renames g rewrites them too.
        if self.lane is not None:
            # One lane of a warp: the position is 32 * (the warp) + the lane, the lane a constant.
            w = self.warps.warp
            self.ranges.update(self.warps.ranges)
            g = ipoly.add(ipoly.mul(w, ipoly.const(warp.LANES)), ipoly.const(self.lane))
            self.domain = [a.name for m in w for a in m]
        else:
            g = self.variable(self.grid * self.block)
            self.domain = [a.name for m in g for a in m]
        if self.grid == 1 or not g:
            lane, block = g, {}
        elif self.block == 1:
            lane, block = {}, g
        else:
            lane = ipoly.poly(IBin("%", ipoly.expr(g), IConst(self.block)), self.hi)
            block = ipoly.poly(IBin("//", ipoly.expr(g), IConst(self.block)), self.hi)
        self.env["%lane"], self.env["%block"] = lane, block
        args = []
        for prm in params:
            name = prm.value
            if name in self.L.rank_params:
                # The rank's coordinate along a mesh axis, which the launcher passes.
                if prm.type != "int":
                    self.fail(f"parameter {name}: a rank is an int")
                axis = self.L.rank_params[name]
                args.append(("rank", axis))
                self.env[name] = {(IVar(self.L.rank_vars[axis]),): 1}
                self.frames[0].local.add(name)
                continue
            if name in self.L.peers:
                # Another rank's memory, which an earlier launch wrote there. The launcher waits
                # for every rank to finish the launches before this one, and for every rank to
                # finish this one before the next, so it reads what they left.
                buffer, coords = self.L.peers[name]
                table = isinstance(coords, int)
                buf = self.L.buffers.get(buffer)
                if (prm.type != ("const float**" if table else "const float*") or buf is None or buf.written is None
                        or buf.shared or buf.kind != "real"):
                    self.fail(f"parameter {name}: a peer pointer is a const float* (a table of them a const float* "
                              "const*) to memory an earlier launch wrote")
                held = self.L.elements.setdefault(buffer, prm.kids[0])
                if held != prm.kids[0]:
                    self.fail(f"parameter {name}: buffer {buffer} holds {held} elements, and this kernel takes it "
                              f"as {prm.kids[0]}")
                args.append(("peer", buffer, name))
                self.env[name] = _Table(buffer, coords) if table else _Pointer(buffer, {}, True, coords)
                self.frames[0].local.add(name)
                continue
            if prm.type == "int":
                # A size the text declared: the number it is in this call, which the launcher passes.
                if name not in self.L.sizes:
                    self.fail(f"parameter int {name} is not a size declared with `// lemma: size {name} INPUT AXIS`")
                args.append(self.L.sizes[name])
                self.env[name] = ipoly.const(self.L.sizes[name])
                self.frames[0].local.add(name)
                continue
            target = self.who if name == "out" else name      # the older convention: `out` is the kernel's own buffer
            if target in self.L.updates.values():
                # It has no memory of its own to bind: it is the input's, under the input's name.
                source = next(i for i, o in self.L.updates.items() if o == target)
                self.fail(f"parameter {name}: {target} is {source} updated in place, and is passed as {source}")
            if prm.type in ("const float*", "const int*"):
                buf = self.L.buffers.get(target)
                kind = "real" if "float" in prm.type else "index"
                if buf is None or buf.kind != kind or buf.shared:
                    self.fail(f"parameter {name} is not a {kind} input or a buffer written by an earlier launch")
                top = clang.top(prm.kids[0])
                if kind == "index" and top is not None and prm.kids[0] != "int" and (self.L.bounds.get(target) is None
                                                            or self.L.bounds[target] - 1 > top):
                    # its elements must hold every index the spec allows, or they would wrap
                    self.fail(f"parameter {name}: {prm.kids[0]} elements do not hold every index of {target} "
                              f"(below {self.L.bounds.get(target)})")
            elif prm.type == "float*":
                if target in {i.name for i in self.L.spec.inputs} and target not in self.L.updates:
                    self.fail(f"parameter {name}: an input is read through a const pointer, unless an "
                              f"`// lemma: update OUTPUT {name}` line says it is updated in place")
                buf = self.L.buffers.get(target)
                if buf is None:
                    size = core._size(self.L.held[target]) if target in self.L.out_shapes else None
                    buf = self.L.buffers[target] = Buffer(target, "real", size)
            else:
                self.fail(f"parameter {name} has type {prm.type}; parameters are float* or int* buffers, or "
                          "an int size")
            if target in [a[1] if isinstance(a, tuple) and a[0] == "accessor" else a for a in args]:
                self.fail(f"buffer {target} is passed twice")
            # One buffer holds one element type: a parameter of another type would read its
            # bytes as other numbers.
            held = self.L.elements.setdefault(target, prm.kids[0])
            if held != prm.kids[0]:
                self.fail(f"parameter {name}: buffer {target} holds {held} elements, and this "
                          f"kernel takes it as {prm.kids[0]}")
            if len(prm.kids) > 1 and prm.kids[1] == "accessor":
                # A tensor accessor, passed by value: a struct of the buffer's address and the
                # sizes and strides of its tensor, which the kernel reads only the address of
                # (`clang._Reader.accessor`). The launcher does not build it yet: it refuses the launch.
                self.L.accessors[prm.kids[2]] = prm.kids[3]
                args.append(("accessor", target, prm.kids[2], prm.kids[3]))
            else:
                args.append(target)
            self.env[name] = _Pointer(target, {}, prm.type.startswith("const"))
            self.frames[0].local.add(name)
        self.args = tuple(args)
        self.block_(body, top=True)
        if self.lane is not None:
            return                  # the warp's lanes are put together (`_Warps.finish`)
        self.finish()
        for name in self.shared:
            del self.L.buffers[name]

    def spend(self):
        self.steps -= 1
        if self.steps < 0:
            self.fail("too many statements to execute")

    def block_(self, body: Node, top: bool = False):
        declared = []
        kids = body.kids if body.op == "block" else (body,)
        for k, st in enumerate(kids):
            if self.exited or self.broke or (self.active and self.active[-1].serial in self.finished):
                break
            self.tail = top and k == len(kids) - 1      # the last statement of the kernel's own body
            self.stmt(st, declared, top)
        for name in declared:
            self.env.pop(name, None)
            self.frames[-1].local.discard(name)

    def stmt(self, st: Node, declared: list, top: bool = False):
        self.spend()
        op = st.op
        if op in ("decl", "assign", "eval") and self._reduces(st) and self.whole() is not None and not self.calls:
            # the reduction is over the lanes of the block, which are variables of their own: the position is
            # read as block and lane first, before the statement takes hold of the arrays that it changes
            self.split()
        if op == "block":
            if st.value == "declarations":
                for k in st.kids:
                    self.stmt(k, declared, top)
            else:
                self.block_(st)
        elif op == "decl":
            with self.full():
                self.declare(st, declared)
        elif op == "assign":
            with self.full():
                self.assign(st)
        elif op == "for":
            self.loop(st, top)
        elif op == "if":
            self.branch(st, top)
        elif op == "sync":
            if self.lane is not None:
                self.fail("a kernel with warp shuffles is read lane by lane, without barriers")
            if not top or self.nested or not self.uniform:
                self.fail("__syncthreads() must be reached by every thread, outside loops and branches")
            self.finish()
        elif op == "return":
            if not st.kids and self.active and self.nested == self.active[-1].entry and self.active[-1].entry > 0:
                # `if (c) { ...; return; }` in a function that returns nothing, where c has one value for every
                # thread (`branch` decided it): the statements after it run for the threads that do not return
                # and for no thread when c holds, whichever it is. Another return is not read.
                self.finished.add(self.active[-1].serial)
            elif st.kids or not top:
                self.fail("a kernel returns only from its own top level, and a function that returns nothing "
                          "returns from a branch that every thread takes")
            else:
                self.exited = True
        elif op == "break":
            # Run only in a loop that is read iteration by iteration (`loop`), under conditions that are decided
            # for every thread: no branch of the loop's body that splits the threads is open (`frames`), and no
            # loop read as a whole sits between. Then every thread leaves the loop here, in this iteration.
            if not self.breakable or len(self.frames) != self.breakable[-1]:
                self.fail("a break is read in a loop that runs iteration by iteration, under conditions that are "
                          "the same for every thread")
            self.broke = True
        elif op == "eval":
            with self.full():
                self.call(st.kids[0], statement=True)
        else:
            self.fail(f"unsupported statement {op}")

    def declare(self, st: Node, declared: list):
        name, shared = st.value[:2]
        if st.type.startswith("float["):
            n = int(st.type[6:-1])
            if n < 1:
                self.fail(f"{name} is an empty array")
            if shared:
                if self.lane is not None:
                    self.fail("a kernel with warp shuffles is read lane by lane, without __shared__ memory")
                if self.nested:
                    self.fail("__shared__ memory is declared at the top of the kernel")
                # Every block has its own copy. Read as one buffer, block after block:
                # a thread reaches only the part that belongs to its own block.
                unique = f"{name}@{self.launch}"
                self.L.buffers[unique] = Buffer(unique, "real", n * self.grid, shared=True, per_block=n)
                self.shared.append(unique)
                self.env[name] = _Pointer(unique, {}, False)
            else:
                self.env[name] = _Array([None] * n, len(self.arrays), len(self.frames))
                self.arrays.append(self.env[name])
        elif st.type.startswith("struct ") and not st.type.endswith("*"):
            # A struct of the thread's own: its cells, held one by one like the elements of an
            # array. Declared without a value it holds nothing yet.
            held = [None] * self.cells(st.type)
            if st.kids:
                held = list(self.record(st.kids[0], st.type))
            self.env[name] = self.own(held, st.type)
        elif st.type == "tempstorage":
            if self.nested or self.calls or self.lane is not None or not self.uniform:
                self.fail("the storage of a block reduction is declared at the top of the kernel")
            self.env[name] = _Storage(st.value[2])
        elif st.type == "bool" and st.kids:
            # `bool b = x < 4 && ...;`: a condition that has the same value for every thread, kept as 0 or 1
            verdict = self.decide(self.condition(st.kids[0]))
            if not isinstance(verdict, bool):
                self.fail(f"{name.split('#')[0]} holds a condition on the thread: a bool is a condition that is the "
                          "same for every thread")
            self.env[name] = ipoly.const(int(verdict))
        elif st.kids:
            self.env[name] = self.lanes(st.kids[0]) if st.type == "float" else self.value(st.kids[0])
        else:
            self.env[name] = _UNSET
        declared.append(name)
        self.frames[-1].local.add(name)

    # -- assignment and stores -----------------------------------------------

    def assign(self, st: Node):
        target, source = st.kids
        op = st.value
        if target.op == "index":
            return self.store(target, op, source)
        if target.op in ("member", "deref") or target.type.startswith("struct "):
            return self.put(self.place(target), target.type, op, source)
        name = target.value
        if name not in self.env:
            self.fail(f"assignment to {name}, which is not in scope")
        frame = self.frames[-1]
        # a float that is a fold stays one in a local of the thread's own, and is an expression elsewhere
        value = self.lanes(source) if target.type == "float" and name in frame.local else self.value(source)
        if target.type == "float":
            if name in frame.local:
                self.env[name] = value if op == "=" else self.combine(op, self.read(name), value)
            elif frame.kind == "sum" and op in ("+=", "-="):
                frame.deltas.setdefault(name, []).append(value if op == "+=" else Neg(value))
            elif frame.kind == "sum":
                raise _Unroll(f"{self.who}: {name} is overwritten inside a loop; a loop may only accumulate "
                              "with += or -=")
            elif name in frame.carried:
                # At the top level of a loop that carries it: every iteration runs this, in order.
                self.env[name] = value if op == "=" else self.combine(op, self.read(name), value)
            else:
                self.fail(f"{name} is assigned inside a loop around stores, or under a condition on the thread")
        elif target.type in ("int", "uint", "long"):
            if name not in frame.local:
                if frame.kind == "sum":
                    raise _Unroll(f"{self.who}: the integer {name} is changed inside a loop")
                self.fail(f"the integer {name} is changed inside a loop around stores or under a condition on the thread")
            if op == "=":
                new = value         # (what it held before is not read: `int a; a = e;` is a first value)
            elif op in ("+=", "-=", "*="):
                old = self.read(name)
                if isinstance(old, _Signed) or isinstance(value, _Signed):
                    new = self.signed(op[0], old, value)
                elif op == "-=":
                    new = self.difference(old, value, target.type)
                else:
                    new = ipoly.add(old, value) if op == "+=" else ipoly.mul(old, value)
            else:
                self.fail(f"unsupported integer assignment {op}")
            self.env[name] = self.checked(new)
        elif target.type.endswith("*") and op == "+=":
            # `p += n`: the pointer moves on by n elements, as `p + n` does. A pointer of the thread's own,
            # or a parameter, at the level of the thread's own statements (every thread moves it alike).
            if name not in frame.local:
                self.fail(f"the pointer {name} is changed inside a loop or a branch")
            old = self.env.get(name, _UNSET)
            if old is _UNSET:
                self.fail(f"{name} is read before it has a value")
            if old is _NULL or old is _MOVED:
                if not isinstance(value, dict) or target.type not in ("bool*", "const bool*"):
                    self.fail("only a pointer to bool that starts as nullptr is moved without pointing at anything")
                self.env[name] = _MOVED
            else:
                self.env[name] = self.binary(Node("binary", target.type, "+", (Node("var", target.type, name), source)))
        elif target.type.endswith("*") and op == "=":
            if name not in frame.local:
                self.fail(f"the pointer {name} is changed inside a loop or a branch")
            if isinstance(value, (_Array, _Cells)):
                # A pointer set where it is declared points at something declared before it,
                # which is there for as long as the pointer is. One set later could outlive
                # what it points at (`float* p; { float a[1]; p = a; } p[0]`).
                self.fail(f"the pointer {name} is set to a struct or an array of the thread's own after its "
                          "declaration: such a pointer is given its value where it is declared")
            self.env[name] = value
        else:
            self.fail(f"unsupported assignment to {name}")

    def combine(self, op: str, old: Expr, value: Expr) -> Expr:
        old, value = (self.realize(v) if isinstance(v, warp.Reduced) else v for v in (old, value))
        if op == "+=" and (warp.folded(old) or warp.folded(value)):
            return warp.combine("sum", old, value, self.fail)
        old, value = self.realize(old), self.realize(value)
        if op == "+=":
            return Add(old, value)
        if op == "-=":
            return Add(old, Neg(value))
        if op == "*=":
            return Mul(old, value)
        if op == "/=":
            return Mul(old, Fn("recip", value))
        self.fail(f"unsupported assignment {op}")

    def read(self, name: str):
        value = self.env.get(name, _UNSET)
        if value is _UNSET:
            self.fail(f"{name} is read before it has a value")
        if value is _POISON:
            raise _Unroll(f"{self.who}: {name.split('#')[0]} is read inside the loop that accumulates into it")
        if value is _MASK:
            self.fail(f"{name.split('#')[0]} is 0xffffffff, the mask of every lane, which only a shuffle reads")
        if value is _MOVED:
            self.fail(f"{name.split('#')[0]} is a null pointer that was moved: it is not read, compared or passed")
        return value

    def mask(self, e: Node) -> bool:
        """Whether the mask argument of a shuffle is 0xffffffff: that literal, or a parameter that holds it."""
        if e.op == "int" and e.value == 0xffffffff:
            return True
        return e.op == "var" and self.env.get(e.value) is _MASK

    def store(self, target: Node, op: str, source: Node):
        if target.type.startswith("struct "):
            return self.put(self.place(target), target.type, op, source)
        base, index = self.value(target.kids[0]), self.value(target.kids[1])
        if isinstance(base, _Array):
            # (read lane by lane, what an array of floats holds may be a fold: the lanes' values meet in it)
            # a block reduction's result is held in the array as it is: only the first thread of the block has it
            return self.write(base, index, op, self.reduce(source) if source.op == "reduce"
                              else self.lanes(source) if self.lane is not None else self.value(source))
        if isinstance(base, _Cells):        # a float of a thread's own struct, reached through a pointer
            return self.put(self.shifted(base, index), target.type, op, source)
        if base is _NULL or base is _MOVED:
            self.fail("a null pointer is not stored through")
        if op != "=":
            self.fail("a store is `buffer[index] = value`")
        if base.const:
            self.fail("store through a const pointer")
        self.access(None, writing=True)
        if self.summing:
            self.fail("a store inside a loop that also accumulates")
        if self.phased is not None and not self.L.buffers[base.buffer].shared:
            # Shared memory is tied to the iteration that stored it; other memory would be
            # read as if every iteration had already written its part.
            self.fail("a loop with __syncthreads() inside stores only into __shared__ memory")
        flat = self.position(base, index, "store to", storing=True)
        while (not self.positional(flat) and not self.calls and not self._calls_in(target)
               and self.take_apart(flat)):
            # The index takes a variable apart: the lane and the block of the position
            # (`p[t * 64 + threadIdx.x]` in a block's own memory), or the row and the column
            # of a lane (`threadIdx.x / 4`, `threadIdx.x % 4`). The variable is now read as
            # those digits. The target is read again in them; it holds no call, so reading
            # it twice changes nothing, and the stored value has not been read yet.
            base, index = self.value(target.kids[0]), self.value(target.kids[1])
            flat = self.position(base, index, "store to", storing=True)
        value = self.value(source)
        self.stores.append(_Store(base.buffer, flat, value, tuple((v, self.ranges[v]) for v in self.domain),
                                  deep=bool(self.calls)))
        self.touched.append(("store", base.buffer, frozenset(flat.items())))
        if self.carrying is not None:
            self.places.append((len(self.stores) - 1, self.env[_PLACE]))

    # -- structs ---------------------------------------------------------------
    #
    # A struct is cells of four bytes (`clang.Record`), and the cells of the memory a struct
    # is read from or written to are floats: a real buffer's elements, or a struct or float
    # array of the thread's own. So a struct's value is the floats in its cells, whatever its
    # fields are declared as, and copying one copies the cells bit for bit: through an int4,
    # 16 bytes of floats move as four floats. What is refused is giving an integer meaning to
    # a float's bits: an int field is never read as a number, nor stored from one.

    def cells(self, ctype: str) -> int:
        """How many cells a float, an int, a struct or an array of them takes."""
        t = ctype.removeprefix("const ").removesuffix("&")
        m = re.fullmatch(r"(.+)\[(\d+)\]", t)
        if m:
            return int(m[2]) * self.cells(m[1])
        if t.startswith("struct ") and t[7:] in self.L.unit.records:
            self.L.layouts.add(t[7:])
            return len(self.L.unit.records[t[7:]].cells)
        if t in ("float", "int", "uint"):
            return 1
        self.fail(f"unsupported type {ctype}")

    def alignment(self, ctype: str) -> int:
        """The multiple of bytes at which C++ requires a value of this type to lie."""
        t = ctype.removeprefix("const ").removesuffix("&").split("[")[0]
        if not t.startswith("struct "):
            return 4
        self.L.layouts.add(t[7:])
        return self.L.unit.records[t[7:]].align

    def own(self, held: list, ctype: str) -> _Array:
        """A new struct of the thread's own, holding `held`."""
        array = _Array(held, len(self.arrays), len(self.frames), align=self.alignment(ctype))
        self.arrays.append(array)
        return array

    def record(self, e: Node, ctype: str) -> _Record:
        """The value of an expression whose type is the struct `ctype`."""
        value = self.value(e)
        if not isinstance(value, _Record) or len(value) != self.cells(ctype):
            self.fail(f"a {ctype.removesuffix('&')} is given the value of another of its type")
        return value

    @staticmethod
    def _lvalue(e: Node) -> bool:
        """Whether an expression names a place: a variable, an element, `*p`, or a field of one."""
        while e.op == "member":
            e = e.kids[0]
        return e.op in ("var", "index", "deref")

    def pointer(self, e: Node):
        """What a pointer points at: a place in a buffer or in a thread's own struct or array."""
        held = self.value(e)
        if isinstance(held, _Array):
            return _Cells(held, 0)
        if not isinstance(held, (_Pointer, _Cells)):
            self.fail("unsupported pointer")
        return held

    def place(self, e: Node):
        """Where a struct, or a part of one, lies: `_Cells` of the thread's own, or a `_Pointer`
        into a buffer."""
        if e.op == "var":
            held = self.read(e.value)
            if isinstance(held, _Array):
                return _Cells(held, 0)
            if isinstance(held, _Cells):        # a reference parameter
                return held
            self.fail(f"{e.value.split('#')[0]} is not a struct")
        if e.op == "member":
            return self.shifted(self.place(e.kids[0]), ipoly.const(e.value[1]))
        if e.op == "deref":
            return self.aligned(self.pointer(e.kids[0]), e.type)
        if e.op == "index":
            base, index = self.pointer(e.kids[0]), self.value(e.kids[1])
            if not isinstance(index, dict):
                self.fail("a subscript is pointer[int]")
            return self.aligned(self.shifted(base, ipoly.mul(index, ipoly.const(self.cells(e.type)))), e.type)
        self.fail("unsupported place")

    def shifted(self, where, offset: dict):
        """The place `offset` cells after `where`."""
        if isinstance(where, _Pointer):
            return _Pointer(where.buffer, self.checked(ipoly.add(where.offset, offset)), where.const, where.rank)
        k = _constant(offset)
        if k is None:
            # each cell is held on its own; a short loop is executed iteration by iteration instead
            raise _Unroll(f"{self.who}: a thread's own struct is used at a position that is not a constant")
        return _Cells(where.array, where.start + k)

    def inside(self, where: _Cells, n: int):
        if where.start + n > len(where.array):
            self.fail(f"a thread's own struct or array of {len(where.array)} cells is used up to cell "
                      f"{where.start + n - 1}")

    def aligned(self, where, ctype: str):
        """C++ lets a value of a type be used only at an address the type's alignment divides,
        and the GPU stops a launch that loads or stores 16 bytes at once from any other. A
        struct of the thread's own lies where its declaration says. A buffer starts at a
        multiple of 16 bytes (the launcher sees to it), so there the offset decides, for
        every thread: each of its terms must be a multiple."""
        need = self.alignment(ctype)
        if need <= 4:
            return where
        if isinstance(where, _Cells):
            fits = where.array.align % need == 0 and (4 * where.start) % need == 0
        else:
            fits = (not self.L.buffers[where.buffer].shared and not self.L.mesh and need <= 16
                    and all(c % (need // 4) == 0 for c in where.offset.values()))
        if not fits:
            self.fail(f"a {ctype} is used at an address that is not known to be a multiple of {need} bytes")
        return where

    def fetch(self, where, ctype: str):
        """What a place holds: a float, or for a struct the floats in its cells."""
        n = self.cells(ctype)
        if isinstance(where, _Pointer):
            got = [self.load_at(where, ipoly.const(k)) for k in range(n)]
        else:
            self.inside(where, n)
            self.access(where.array, writing=False)
            self.touch(where.array, writing=False)
            got = [self.element(where.array, where.start + k) for k in range(n)]
        if ctype.startswith("struct ") and "[" not in ctype and all(isinstance(v, Expr) for v in got):
            return _Record(got)
        if n == 1 and (isinstance(got[0], Expr) if ctype == "float" else
                       isinstance(got[0], dict) and ctype in ("int", "uint")):
            return got[0]
        self.fail(f"a {ctype} is read from memory that holds "
                  f"{'floats' if isinstance(got[0], Expr) else 'integers'}")

    def put(self, where, ctype: str, op: str, source: Node):
        """`place op value` for a struct or for a float in one. In a buffer that is a store of
        every cell; in a struct of the thread's own, a write of each cell."""
        n = self.cells(ctype)
        if ctype.startswith("struct ") and "[" not in ctype:
            if op != "=":
                self.fail("a struct is assigned with =")
            values = list(self.record(source, ctype))
        else:
            values = [self.value(source)]
            if ctype != "float" or not isinstance(values[0], Expr):
                self.fail("the cells of a struct hold floats: only a float is stored in one")
        if isinstance(where, _Pointer):
            if op != "=":
                self.fail("a store is `place = value`")
            return self.store_cells(where, values)
        self.inside(where, n)
        for k, v in enumerate(values):
            self.write(where.array, ipoly.const(where.start + k), op, v)

    def store_cells(self, base: _Pointer, values: list):
        """Store `values` into the cells of a buffer from `base` on.

        Several cells stored at once are one store that runs once for each cell: a variable
        `lane`, below their number, tells the cells apart as a loop's counter would, the
        index is `base + lane`, and the value is the cell's own, chosen by `lane`. The
        values do not mention `lane`: they were read before it existed, so every load in
        them was checked for every thread whichever cell is chosen."""
        if base.const:
            self.fail("store through a const pointer")
        if self.lane is not None:
            self.fail("a kernel with warp shuffles stores one float at a time")
        self.access(None, writing=True)
        if self.summing:
            self.fail("a store inside a loop that also accumulates")
        if self.phased is not None and not self.L.buffers[base.buffer].shared:
            self.fail("a loop with __syncthreads() inside stores only into __shared__ memory")
        n = len(values)
        self.position(base, ipoly.const(n - 1), "store to", storing=True)     # the last cell is inside too
        flat = self.position(base, {}, "store to", storing=True)
        domain = tuple((v, self.ranges[v]) for v in self.domain)
        value = values[-1]
        if n > 1:
            lane = self.L.fresh()
            for k in reversed(range(n - 1)):
                value = Select(IVar(lane), IConst(k), values[k], value)
            flat = ipoly.add(flat, {(IVar(lane),): 1})
            domain += ((lane, n),)
        self.stores.append(_Store(base.buffer, flat, value, domain, deep=bool(self.calls)))
        if self.carrying is not None:
            self.places.append((len(self.stores) - 1, self.env[_PLACE]))

    def write(self, array: _Array, index: dict, op: str, value: Expr):
        """`array[index] op value` for a thread's own array.

        What matters is which loops were opened since the array was declared, because a
        loop is read once for all its iterations. With none, the statement runs once for
        the array and is a plain write at a constant position. Inside loops that are read
        for any value of their counter (`each`), it writes one element for every
        combination of the counters, and the index must name every element exactly once:
        the array is then one expression of the position. Inside loops that are sums, and
        those further in read for any counter, `+=` adds a term to every element named,
        once for every iteration of the sums: the loops collect those terms and add their
        sum when they end. Anything else is not read this way."""
        n = len(array)
        self.access(array, writing=True)
        if op != "=":
            self.access(array, writing=False)       # `+=` reads what it adds to
        k = _constant(index)
        if k is not None and not 0 <= k < n:
            self.fail("a thread's own array is written at a position inside it")
        if self.upper(index) >= n:
            self.fail(f"a thread's own array of {n} elements is written at a position that may reach {self.upper(index)}")
        raw = self.frames[array.home:]
        # A call frame only scopes the names of the callee: the loops and branches around the store
        # are the ones of the frames above that are not call frames (an array of the callee's own
        # is declared inside the call, so its frames start there). A call made from a loop over tiles
        # (a loop with barriers, read once for all of them) is still refused: what it adds on each
        # tile is not what one reading of the tile adds.
        above = [f for f in raw if f.kind != "top"]
        if any(f.tiles and any(g.kind == "top" for g in raw[i + 1:]) for i, f in enumerate(raw)):
            self.fail("a thread's own array is written in straight-line code or in a loop short enough to unroll")
        if not above:                                   # nothing repeats it: straight-line code, or a call
            if k is None:
                self.fail("a thread's own array is written at a constant position, or at the counters of loops "
                          "that write every element")
            self.settle(array)
            array[k] = value if op == "=" else self.combine(op, self.element(array, k), value)
            return
        if any(f.kind in ("domain", "top") for f in above):
            # A loop around stores, a branch on the thread, or a call made from a loop: a
            # reading that stands for many executions cannot follow a write each one repeats.
            self.fail("a thread's own array is written in straight-line code or in a loop short enough to unroll")
        sums = 0
        while sums < len(above) and above[sums].kind == "sum":
            sums += 1
        counters = [f.counter for f in above[sums:]]
        if any(f.kind != "each" for f in above[sums:]):
            raise _Unroll(f"{self.who}: a thread's own array accumulates in sums, at the counters of the loops "
                          "inside them")
        self.touch(array, writing=True)
        if counters:
            at, digits = self.spread(index, counters, n)
            value = self.tidy(core.subst(value, digits))
        elif k is None:
            raise _Unroll(f"{self.who}: a thread's own array is written at a position that changes in a loop")
        if sums:
            if op not in ("+=", "-="):
                raise _Unroll(f"{self.who}: a thread's own array is overwritten inside a loop; a loop may only "
                              "accumulate into it with += or -=")
            term = value if op == "+=" else Neg(value)
            above[sums - 1].adds.setdefault(array.uid, []).append((at, term) if counters else (k, term))
            return
        if op != "=":
            value = self.combine(op, self.at(array, {(IVar(at),): 1}), value)
        array[:] = [None] * n
        array.at, array.each = at, value

    @contextmanager
    def full(self):
        """Evaluate one full expression: see `access`."""
        self.fulls.append(_Full(len(self.active)))
        try:
            yield
        finally:
            self.fulls.pop()

    def access(self, array: _Array | None, writing: bool):
        """A store into a buffer (`array` is None), or a read or a write of a struct or an array
        of the thread's own, is about to be made: refuse it where the calls being run do not
        let its moment be known.

        C++14 does not order the operands of an expression, and a function called from one
        runs before or after the others, the compiler's choice. `ret[i + bump(a)] = a[0]`
        stores the old a[0] or the one bump wrote. So within one full expression, if a call
        writes a struct or an array of its caller's, nothing else in that expression reads
        or writes the same struct or array: not the expression itself, not another call made
        from it. Then every order gives one result, and the order the reader takes is as
        good as any. What a call does to itself is its own business (the reads and writes of
        one call are ordered by its statements), and so is everything a call does that is a
        statement of its own, `f(v, v.x);`: its arguments are evaluated before it runs, and
        nothing comes after. The store an assignment ends with comes after both its sides
        and counts for nothing here; what `+=` reads of its target does count. A whole
        struct or array is one thing here, whichever cell is touched.

        A store into a buffer needs no such rule: a phase does not read memory it stores,
        and stores each element once (`finish`).

        The arms of `?:`, the right side of `&&` and `||`, and the condition and increment
        of a loop are read as values, once, where C++ evaluates them once, never, or once an
        iteration. A call there (`maybe`, marked by the reader) makes no store and no write
        to its caller's memory at all.

        All this looks at what a call does, not at the types it is passed: what it may
        write by its parameters' types is the reader's matter (`clang._Reader.value`), and
        this holds whether or not const kept its word. The caller's memory is what the
        thread had declared before the call: a struct passed by value, or a local of the
        callee, is the callee's own."""
        for call in self.active:
            if call.maybe and writing and (array is None or array.uid < call.born):
                self.fail(f"call of {call.name} where C++ may not evaluate it exactly once: it stores, or "
                          "writes a struct or an array of its caller's")
        if array is None:
            return
        opened = {full.depth for full in self.fulls}
        for depth, call in enumerate(self.active):
            if writing and not call.alone and array.uid < call.born and depth not in opened:
                self.fail(f"call of {call.name} writes a struct or an array of its caller's from an expression "
                          "the reader does not follow the order of")
        for full in self.fulls:
            tag = None
            if len(self.active) > full.depth:
                call = self.active[full.depth]
                if array.uid >= call.born or call.alone:
                    continue        # the call's own memory, or all of the statement that it is
                tag = call
            elif writing:
                continue            # the store an assignment ends with
            (full.writes if writing else full.reads).setdefault(array.uid, set()).add(tag)
            writers = full.writes.get(array.uid, set())
            if writers and len(writers | full.reads.get(array.uid, set())) > 1:
                self.fail(f"call of {sorted(w.name for w in writers)[0]} inside an expression writes a struct or "
                          "an array of its caller's that the expression also uses elsewhere: C++ does not say "
                          "in which order, so such a call is a statement of its own")

    def touch(self, array: _Array, writing: bool):
        """Note that the loops being read, opened since the array was declared, read or
        write it. A loop is read once for all its iterations, which is right only if no
        iteration sees what another one wrote: a loop that both reads and writes an
        array is not read that way. (`c[i] += e` reads only the element it writes.)
        Arrays are told apart by what they are, not by the names that reach them."""
        for frame in self.frames[array.home:]:
            if frame.kind not in ("sum", "each"):
                continue
            if array.uid in (frame.reads if writing else frame.writes):
                raise _Unroll(f"{self.who}: a thread's own array is read inside a loop that writes it")
            (frame.writes if writing else frame.reads).add(array.uid)

    def spread(self, index: dict, counters: list[str], n: int) -> tuple[str, dict]:
        """For an index that names each of n elements once as the counters run: a new
        variable for the position, and every counter as a digit of it."""
        coefficient = {}
        for m, c in index.items():
            if len(m) == 1 and isinstance(m[0], IVar) and m[0].name in counters:
                coefficient[m[0].name] = c
            else:
                raise _Unroll(f"{self.who}: a thread's own array is written at {core.pi(ipoly.expr(index))}, which is "
                              "not a row-major position of the counters of the loops around the statement")
        if set(coefficient) != set(counters):
            raise _Unroll(f"{self.who}: several iterations write the same element of a thread's own array")
        order = sorted(counters, key=lambda v: coefficient[v])
        unit, units = 1, {}
        for v in order:
            if coefficient[v] != unit:
                raise _Unroll(f"{self.who}: a thread's own array is written at {core.pi(ipoly.expr(index))}, which "
                              "skips or repeats elements")
            units[v] = unit
            unit *= self.ranges[v]
        if unit != n:
            raise _Unroll(f"{self.who}: a loop writes {unit} of the {n} elements of a thread's own array")
        at = self.L.fresh()
        self.ranges[at] = n
        digits = {v: ipoly.canon(IBin("%", IBin("//", IVar(at), IConst(units[v])), IConst(self.ranges[v])), self.hi)
                  for v in order}
        return at, digits

    def at(self, array: _Array, index: dict) -> Expr:
        """The element of a thread's own array at `index`, which is inside it."""
        k = _constant(index)
        if array.each is None:
            if k is None:
                raise _Unroll(f"{self.who}: a thread's own array is read at a position that changes in a loop, and "
                              "no loop has written every element of it at its counter")
            return self.element(array, k)
        return self.tidy(core.subst(array.each, {array.at: ipoly.expr(index)}))

    def settle(self, array: _Array):
        """Hold the elements one by one again, for a write at a constant position."""
        if array.each is not None:
            array[:] = [self.at(array, ipoly.const(k)) for k in range(len(array))]
            array.at = array.each = None

    def accumulate(self, inner: _Frame, k: str, trip):
        """A sum has been read: add what it collected for the thread's arrays.

        If the array was declared just outside the loop, every element named gets the sum
        of its terms over the loop. If a sum encloses this one too, the sums of the terms
        are terms of that one."""
        outer = self.frames[-1]
        for uid, terms in inner.adds.items():
            holders = {id(v): v for v in self.env.values() if isinstance(v, _Array) and v.uid == uid}
            if len(holders) != 1:
                self.fail("an array accumulated in a loop is not in scope where the loop ends")
            array, = holders.values()
            between = [f for f in self.frames[array.home:] if f.kind != "top"]       # (a call only scopes names: `write`)
            if between:
                outer = between[-1]
                if outer.kind != "sum":
                    self.fail("a thread's own array accumulates across a loop that is not a sum")
                outer.adds.setdefault(uid, []).extend((where, Sum(k, trip, term)) for where, term in terms)
                continue
            if all(isinstance(where, int) for where, _ in terms):
                self.settle(array)
                for where in sorted({where for where, _ in terms}):
                    total = None
                    for w, term in terms:
                        if w == where:
                            total = term if total is None else Add(total, term)
                    array[where] = Sum(k, trip, total, self.element(array, where))
                continue
            if any(isinstance(where, int) for where, _ in terms) or array.each is None:
                # some elements by their own, some by the counter; or added to elements held one by one
                raise _Unroll(f"{self.who}: a loop accumulates into a thread's own array at its counter, and the "
                              "array was not written whole at a counter before it")
            at = terms[0][0]
            total = None
            for where, term in terms:
                term = term if where == at else self.tidy(core.subst(term, {where: IVar(at)}))
                total = term if total is None else Add(total, term)
            before = self.at(array, {(IVar(at),): 1})
            array[:] = [None] * len(array)
            array.at, array.each = at, Sum(k, trip, total, before)

    def positional(self, flat: dict) -> bool:
        """Is the index a constant plus multiples of the variables that tell the executions apart?"""
        return all(m == () or (len(m) == 1 and isinstance(m[0], IVar) and m[0].name in self.domain) for m in flat)

    def take_apart(self, flat: dict) -> bool:
        """Read as its digits every variable that the thread takes apart with / and %.

        A variable v below n that the kernel uses as v / c and v % c, for constants
        c1 | c2 | ... | n, is the mixed-radix number of its digits: v = d0 + d1 * c1 +
        d2 * c2 + ..., with d0 < c1, d1 < c2 / c1 and so on. Those digits become the
        variables, one value of v for every combination of them, and every quotient and
        remainder of v the thread holds is then a sum of digits. The cuts are collected
        from the index of the store and from everything in scope, so that one reading
        serves all of them. Returns whether any variable was taken apart."""
        cuts: dict[str, set[int]] = {}

        def walk(atom):
            """(variable, the unit the atom counts it in) for v, v / c, v % c and their nestings."""
            if isinstance(atom, IVar):
                return (atom.name, 1) if atom.name in self.domain else None
            if isinstance(atom, IBin) and atom.op in ("//", "%") and isinstance(atom.b, IConst):
                inner = walk(atom.a)
                if inner is None:
                    return None
                v, unit = inner
                cut = unit * atom.b.value
                cuts.setdefault(v, set()).add(cut)
                return (v, cut) if atom.op == "//" else (v, unit)
            return None

        def collect(p: dict):
            for mono in p:
                for atom in mono:
                    if not isinstance(atom, IVar):
                        walk(atom)

        collect(flat)
        wanted = set(cuts)                   # only variables the store itself takes apart
        for held in self.env.values():
            if isinstance(held, dict):
                collect(held)
            elif isinstance(held, _Pointer):
                collect(held.offset)
        changed = False
        for v in sorted(wanted):
            n = self.ranges.get(v)
            chain = sorted(c for c in cuts[v] if 1 < c < (n or 0))
            if n is None or not chain or any(b % a for a, b in zip(chain, chain[1:] + [n])):
                continue                     # not the digits of one number: left as it is
            position, names = {}, []
            for unit, size in zip([1] + chain, [b // a for a, b in zip([1] + chain, chain + [n])]):
                digit = self.variable(size)
                names = [a.name for m in digit for a in m] + names
                position = ipoly.add(position, ipoly.mul(digit, ipoly.const(unit)))
            self.domain = [d for d in self.domain if d != v] + names
            del self.ranges[v]
            self.substitute({v: ipoly.expr(position)})
            changed = True
        return changed

    @staticmethod
    def _reduces(e: Node) -> bool:
        stack = [e]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "reduce":
                    return True
                stack.extend(n.kids)
        return False

    @staticmethod
    def _calls_in(e: Node) -> bool:
        stack = [e]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "call":
                    return True
                stack.extend(n.kids)
        return False

    def position(self, base: _Pointer, index: dict, what: str, storing: bool = False) -> dict:
        """Where `base[index]` lies in its buffer. In shared memory that is inside the
        copy of the thread's own block; in shared memory that a loop with barriers
        rewrites, inside the copy of that block's current iteration."""
        flat = self.checked(ipoly.add(base.offset, index))
        buf = self.L.buffers[base.buffer]
        if not buf.shared:
            return flat
        where = buf.name.split('@')[0]
        if self.upper(flat) >= buf.per_block:
            self.fail(f"{what} {where}: index may reach {self.upper(flat)}, past the end of "
                      f"a buffer of {buf.per_block}")
        block = self.env["%block"]           # the block's linear number: every block has its own copy
        if storing and self.phased is not None and buf.loop is None:
            if buf.regions:
                self.fail(f"{where} is written before a loop with barriers and again inside it")
            # Every iteration overwrites it: one copy for each, like one copy for each block.
            buf.loop, buf.iterations = self.phased, self.ranges[self.phased]
            buf.size = buf.per_block * self.grid * buf.iterations
        if buf.loop is not None:
            if buf.loop != self.phased:
                self.fail(f"{where} is rewritten by a loop with barriers and is used only inside that loop")
            block = ipoly.add(ipoly.mul(block, ipoly.const(buf.iterations)), {(IVar(buf.loop),): 1})
        return self.checked(self.rejoin(ipoly.add(ipoly.mul(block, ipoly.const(buf.per_block)), flat)))

    def element(self, array: _Array, k: int):
        if array.each is not None:
            return self.at(array, ipoly.const(k))
        if array[k] is None:
            self.fail("an array element is read before it is written")
        return array[k]

    def finish(self):
        """End a phase: every store of the phase becomes a definition."""
        claimed: list[tuple[str, int, int]] = []
        pending = []
        self.regroup()
        whole = self.take_reads()
        for s in self.stores:
            buf = self.L.buffers[s.buffer]
            if buf.name in self.ldg:
                self.fail(f"{buf.name} is read with __ldg and written by the same launch: __ldg reads memory "
                          "that no thread of the launch writes")
            if buf.name in self.peer_reads:
                self.fail(f"{buf.name} is read on another rank and written by the same launch")
            if buf.name in whole:
                self.rewrite(s, buf)
                continue
            if buf.name in self.L.updates:
                (self.update_whole if self.warps is not None else self.update)(s, buf)
                continue
            lo, order = self.cover(s)
            shape = tuple(n for _, n in order) or (1,)
            hi = lo + core._size(shape)
            if buf.size is not None and hi > buf.size:
                self.fail(f"store to {buf.name.split('@')[0]}: index may reach {hi - 1}, past the end of a buffer of {buf.size}")
            for name, a, b in claimed:
                if name == buf.name and a < hi and lo < b:
                    self.fail(f"two stores write the same elements of {buf.name.split('@')[0]}")
            for name, a, b in self.loads:
                if name == buf.name and a < hi and lo < b:
                    self.fail(f"{buf.name.split('@')[0]} is read and written between the same two barriers")
            if self.grid > 1 and not buf.shared:
                # A barrier holds back the threads of one block only. Another block may
                # still be in the phase that read this memory, so it is not overwritten.
                for name, a, b in self.earlier:
                    if name == buf.name and a < hi and lo < b:
                        self.fail(f"{buf.name} is read before a barrier and written after it in a launch of "
                                  f"{self.grid} blocks, and blocks do not wait for each other")
            claimed.append((buf.name, lo, hi))
            pending.append((buf, lo, hi, shape, order, s))
        for buf, lo, hi, shape, order, s in pending:
            kept = []
            for r in buf.regions:
                if r.hi <= lo or hi <= r.lo:
                    kept.append(r)
                elif not (lo <= r.lo and r.hi <= hi):
                    self.fail(f"a store overwrites part of what {r.name} holds")
                elif r.launch == self.launch and self.grid > 1 and not buf.shared:
                    # Which of the two stores lands last depends on which block runs last.
                    self.fail(f"{buf.name} is written twice in a launch of {self.grid} blocks, and blocks "
                              "do not wait for each other")
            if buf.name in self.L.out_shapes and (buf.written is not None or (lo, hi) != (0, buf.size)):
                self.fail(f"the output {buf.name} is written once, whole, by a single store")
            name = self.L.name(buf)
            d = Def(name, tuple(v for v, _ in order) or (self.L.fresh(),), shape, s.value)
            # An output takes the spec's shape, even a 0-d one: () is a shape, not a missing one.
            want = (self.L.held[buf.name] if buf.name in self.L.out_shapes
                    else self.L.shapes.get(buf.name.split("@")[0]))
            if want is None and len(d.vars) == 1:
                want = _digits(d)       # private memory without a declared shape: the layout its value uses
            if want is not None and want != shape:
                if core._size(want) != core._size(shape) or any(n < 1 for n in want):
                    self.fail(f"{buf.name}: shape {list(want)} does not have the {core._size(shape)} elements stored")
                d = self.reshape(d, want)
            held = d.shape
            if self.L.mesh:
                us = tuple(self.L.rank_vars.values())
                d = Def(d.name, us + d.vars, tuple(self.L.rank_ranges[u] for u in us) + d.shape, d.body)
            self.L.defs.append(d)
            buf.regions = kept + [Region(lo, hi, name, held, self.launch)]
            buf.written = self.launch
        self.earlier.extend(load for load in self.loads if not self.L.buffers[load[0]].shared)
        self.stores, self.loads, self.reads = [], [], []

    def regroup(self):
        """Stores made inside a call that are not a one-to-one position of the executions as they
        stand, put right at the end of the phase: the variables they take apart are read as
        digits, and stores of one thread to one buffer a fixed step apart are one store with one
        more variable, the way several cells stored at once are (`store_cells`).

        Inside a call the variables cannot be changed where the store is made: what the caller
        holds would still use the old ones (`take_apart`). A store holds its own index, value
        and domain, so at the end of the phase its variables can be changed as a whole.
        Stores that were made by the same executions (the same buffer, the same domain) are put
        right together, for they must use the same digits. A group is left as it was unless the
        result is a store that names its elements one to one, so what is refused is refused as
        before, and what is read is held to everything a store is held to: it is one store whose
        executions, lane included, write each element once.

        The merged store's value chooses by the lane, `select(lane == 0, v0, select(lane == 1,
        v1, ...))`: every store the thread made, in the element the lane names. Each store ran
        for every execution of the domain, unconditionally (a branch on the thread narrows the
        domain, so stores of two arms never share one), so the elements and the values are
        those the stores wrote."""
        groups: dict = {}
        for s in self.stores:
            if s.deep:
                groups.setdefault((s.buffer, s.domain), []).append(s)
        for (buffer, domain), group in groups.items():
            try:
                for s in group:
                    self.cover(s)
                continue                    # each is a one-to-one position already
            except Reject:
                pass
            made = self.regrouped(buffer, domain, group)
            if made is None:
                continue
            new, moved = made
            first = next(k for k, s in enumerate(self.stores) if s is group[0])
            self.stores = [s for s in self.stores if not any(s is g for g in group)]
            self.stores.insert(first, new)
            self.reads = [moved.get(id(r), r) for r in self.reads]

    def regrouped(self, buffer: str, domain: tuple, group: list, by_digit: bool = False):
        """The one store, and the loads of the buffer by the same executions with their variables
        changed likewise, that a group of stores (`regroup`) is made into, or None. The lanes of a warp
        (`_Warps.stored`) pass `by_digit`: their stores, one formula of the element they write, are that formula
        with the constants as digits of the lane (`warp.by_index`); a thread's own stores (`regroup`) are chosen
        among by the lane, as they always were."""
        names = dict(domain)
        mates = [r for r in self.reads if r.buffer == buffer and r.domain == domain]
        for v, n in domain:
            self.ranges.setdefault(v, n)
        cuts: dict[str, set[int]] = {}

        def walk(atom):
            """(variable, the unit the atom counts it in) for v, v / c, v % c and their nestings."""
            if isinstance(atom, IVar):
                return (atom.name, 1) if atom.name in names else None
            if isinstance(atom, IBin) and atom.op in ("//", "%") and isinstance(atom.b, IConst):
                inner = walk(atom.a)
                if inner is None:
                    return None
                v, unit = inner
                cut = unit * atom.b.value
                cuts.setdefault(v, set()).add(cut)
                return (v, cut) if atom.op == "//" else (v, unit)
            return None

        for p in [s.index for s in group] + [r.flat for r in mates]:
            for mono in p:
                for atom in mono:
                    if not isinstance(atom, IVar):
                        walk(atom)
        # a variable v below n that is used as v / c and v % c, for constants c1 | c2 | ... | n,
        # is the mixed-radix number of its digits (`take_apart`)
        mapping, new_domain = {}, []
        for v, n in domain:
            chain = sorted(c for c in cuts.get(v, ()) if 1 < c < n)
            if not chain or any(b % a for a, b in zip(chain, chain[1:] + [n])):
                new_domain.append((v, n))
                continue
            position, digits = {}, []
            for unit, size in zip([1] + chain, [b // a for a, b in zip([1] + chain, chain + [n])]):
                digit = self.variable(size)
                digits = [(a.name, size) for m in digit for a in m] + digits
                position = ipoly.add(position, ipoly.mul(digit, ipoly.const(unit)))
            mapping[v] = ipoly.expr(position)
            new_domain += digits
        new_domain = tuple(new_domain)

        def poly(p):
            return self.checked(ipoly.poly(core.subst_i(ipoly.expr(p), mapping), self.hi)) if mapping else p

        stores = [_Store(s.buffer, poly(s.index), self.tidy(core.subst(s.value, mapping)) if mapping else s.value,
                         new_domain, s.deep) for s in group]
        moved = {id(r): _Read(r.buffer, poly(r.flat), new_domain, r.lo, r.hi) for r in mates}
        if len(stores) == 1:
            merged = stores[0]
        else:
            # one store per element it writes, a fixed step apart: the lane takes it from one to the next
            at = []
            for s in stores:
                diff = dict(s.index)
                for m, c in stores[0].index.items():
                    diff[m] = diff.get(m, 0) - c
                diff = {m: c for m, c in diff.items() if c}
                if not all(m == () for m in diff):
                    return None             # they differ by more than a number
                at.append(diff.get((), 0))
            order = sorted(range(len(stores)), key=lambda k: at[k])
            step = at[order[1]] - at[order[0]]
            if step < 1 or any(at[order[k]] - at[order[0]] != k * step for k in range(len(order))):
                return None                 # a fixed step, from the first to the last
            lane, n = self.L.fresh(), len(stores)
            first = stores[order[0]]
            # Stores that are one formula of the element they write, differing in the row and the half of the row
            # that they are for (`warp.by_index`), are that formula with those as digits of the lane; any other
            # are chosen among by the lane.
            value = warp.by_index([stores[k].value for k in order], lane) if by_digit else None
            if value is None:
                value = stores[order[-1]].value
                for k in reversed(range(n - 1)):
                    value = Select(IVar(lane), IConst(k), stores[order[k]].value, value)
            merged = _Store(buffer, ipoly.add(first.index, {(IVar(lane),): step}), value, new_domain + ((lane, n),),
                            True, tuple(stores[k].index for k in order), lane)
        try:
            self.cover(merged)
        except Reject:
            return None
        return merged, moved

    def take_reads(self) -> set:
        """The loads of this phase from inputs updated in place (`_Read`): which of those inputs
        have only the thread's own elements read. The others are ordinary loads, and a store
        to the same buffer in the phase is refused as one that is read and written between two
        barriers."""
        whole, held = set(), {}
        for r in self.reads:
            held.setdefault(r.buffer, []).append(r)
        self.reads = []
        for name, reads in held.items():
            stores = [s for s in self.stores if s.buffer == name]
            if len(stores) == 1 and self.owned(stores[0], reads):
                whole.add(name)
            else:
                self.loads.extend((r.buffer, r.lo, r.hi) for r in reads)
        return whole

    def owned(self, s: _Store, reads: list) -> bool:
        """Whether the phase's one store into an input that an update line says is overwritten
        rewrites all of it, and every load of that input in the phase reads an element the same
        execution writes: then no thread reads what another writes, whichever block or lane runs
        first, and each read comes before the store of that element in the thread's own order
        (a load made after a store to the buffer is no `_Read`: `load_at`).

        The store names each of its elements once (`cover`), so the thread and iteration that
        writes an element is the one whose index is that element. A load made by the same
        executions (the same variables with the same ranges: it is in the same loops and
        branches) at an index that is, as a polynomial in those variables, one of the
        indexes the store was made of, reads exactly what that execution writes."""
        buf = self.L.buffers[s.buffer]
        try:
            lo, order = self.cover(s)
        except Reject:
            return False
        if lo != 0 or core._size(tuple(n for _, n in order) or (1,)) != buf.size or buf.written is not None:
            return False
        domain = s.domain[:-1] if s.lane is not None else s.domain
        parts = s.parts or (s.index,)
        return all(r.domain == domain and r.flat in parts for r in reads)

    def rewrite(self, s: _Store, buf: Buffer):
        """The phase's store into an input that an update line declares is overwritten, which
        rewrites the whole of it from its own old elements (`owned`): the output is the stored
        value, which reads the input as it was before the launch."""
        where, out = buf.name, self.L.updates[buf.name]
        if any(name == where for name, _, _ in self.loads + self.earlier):
            self.fail(f"{where} is updated in place by one store, which no other load of {where} may come before "
                      "or after")
        shape = self.L.out_shapes[out]
        lo, order = self.cover(s)
        inner = tuple(n for _, n in order) or (1,)
        d = Def(out, tuple(v for v, _ in order) or (self.L.fresh(),), inner, s.value)
        if inner != shape:
            d = self.reshape(d, shape)
        self.L.defs.append(d)
        buf.regions = [Region(0, buf.size, out, shape, self.launch)]
        buf.written = self.launch

    def update(self, s: _Store, buf: Buffer):
        """A store into an input that an `// lemma: update OUTPUT INPUT` line declared: one
        row of it, the row named by an element of an index input, every element of that
        row once. It defines the output: the stored value in that row, the input elsewhere.

        The launch that stores reads nothing from the buffer, in any phase, so no thread
        can see the row half written; and there is one such store for the buffer, so the
        rows it does not touch hold the input from the first launch to the last."""
        where, out = buf.name, self.L.updates[buf.name]
        shape = self.L.out_shapes[out]
        if buf.written is not None:
            self.fail(f"{where} is updated in place by one store, and it has one already")
        if any(name == where for name, _, _ in self.loads + self.earlier):
            self.fail(f"the launch that stores a row of {where} reads nothing from it")
        stride = core._size(shape[1:])
        names = dict(s.domain)
        rows = [m for m in s.index
                if m != () and not (len(m) == 1 and isinstance(m[0], IVar) and m[0].name in names)]
        atom = rows[0][0] if len(rows) == 1 and len(rows[0]) == 1 else None
        if (not isinstance(atom, IRead) or s.index[rows[0]] != stride
                or not all(isinstance(i, IConst) for i in atom.idx)):
            self.fail(f"store to {where}: the index is the row, an element of an index input such as position[0], "
                      f"times the {stride} elements of a row, plus the place in the row")
        limit = self.L.bounds.get(atom.tensor)
        if limit is None or limit > shape[0]:
            self.fail(f"store to {where}: {atom.tensor} is not known to stay below its {shape[0]} rows")
        inside = {m: c for m, c in s.index.items() if m != rows[0]}
        lo, order = self.cover(_Store(s.buffer, inside, s.value, s.domain))
        inner = tuple(n for _, n in order) or (1,)
        if lo != 0 or core._size(inner) != stride:
            self.fail(f"store to {where}: the launch writes every element of the row once, and nothing else")
        d = Def(out, tuple(v for v, _ in order) or (self.L.fresh(),), inner, s.value)
        rest = shape[1:] or (1,)
        if rest != inner:
            d = self.reshape(d, rest)
        row = self.L.fresh()
        kept = tuple(IVar(v) for v in d.vars) if shape[1:] else ()
        body = core.Select(IVar(row), atom, d.body, Read(where, (IVar(row), *kept)))
        vars = (row, *d.vars) if shape[1:] else (row,)
        if not shape[1:]:
            body = core.subst(body, {d.vars[0]: IConst(0)})
        self.L.defs.append(Def(out, vars, shape, _tidy(body, dict(zip(vars, shape)), self.L.bounds, self.who)))
        buf.regions = [Region(0, buf.size, out, shape, self.launch)]
        buf.written = self.launch

    def update_whole(self, s: _Store, buf: Buffer):
        """A store into an input that an `// lemma: update OUTPUT INPUT` line declared, by a kernel
        whose lanes were read one at a time (`_Warps`): the launch rewrites every element of the
        input once, and the output is those new values. `_Warps.finish` has seen to what makes
        that right wherever the lanes run: an element is read only by the lane that stores it,
        before it stores it, and the stores of the lanes are one to one with the elements."""
        where, out = buf.name, self.L.updates[buf.name]
        shape = self.L.out_shapes[out]
        if buf.written is not None:
            self.fail(f"{where} is updated in place by one store, and it has one already")
        lo, order = self.cover(s)
        inner = tuple(n for _, n in order) or (1,)
        if lo != 0 or core._size(inner) != core._size(shape):
            self.fail(f"the launch rewrites {where} whole and once: {core._size(inner)} elements from {lo} "
                      f"of the {core._size(shape)} there are")
        d = Def(out, tuple(v for v, _ in order) or (self.L.fresh(),), inner, s.value)
        if inner != shape:
            d = self.reshape(d, shape)
        self.L.defs.append(d)
        buf.regions = [Region(0, buf.size, out, shape, self.launch)]
        buf.written = self.launch

    def cover(self, s: _Store) -> tuple[int, list[tuple[str, int]]]:
        """Check that the store's executions and the elements they write correspond
        one to one, and return the first element and the variables from the
        slowest to the fastest."""
        where = s.buffer.split("@")[0]
        coefficient = {}
        lo = 0
        names = dict(s.domain)
        for m, c in s.index.items():
            if m == ():
                lo = c
            elif len(m) == 1 and isinstance(m[0], IVar) and m[0].name in names:
                coefficient[m[0].name] = c
            else:
                self.fail(f"store to {where}: the index {core.pi(ipoly.expr(s.index))} is not a row-major position "
                          "of the thread and the loops around the store")
        missing = [v for v in names if v not in coefficient]
        if missing:
            self.fail(f"store to {where}: several threads or iterations write the same element")
        order = sorted(names.items(), key=lambda item: -coefficient[item[0]])
        stride = 1
        for v, n in reversed(order):
            if coefficient[v] != stride:
                self.fail(f"store to {where}: the index {core.pi(ipoly.expr(s.index))} skips or repeats elements")
            stride *= n
        return lo, order

    def reshape(self, d: Def, shape: tuple[int, ...]) -> Def:
        """The same elements in row-major order, under another shape."""
        vars = tuple(self.L.fresh() for _ in shape)
        flat = core.flat_index(tuple(IVar(v) for v in vars), shape)
        old = core.unflat_index(flat, d.shape)
        body = core.subst(d.body, dict(zip(d.vars, old, strict=True)))
        ranges = {**self.L.rank_ranges, **dict(zip(vars, shape))}      # a peer's rank may be read here
        return Def(d.name, vars, shape, _tidy(body, ranges, self.L.bounds, self.who))

    # -- loops ---------------------------------------------------------------

    def loop(self, st: Node, top: bool = False):
        init, cond, step, body = st.kids
        if step.op == "block" and step.value == "comma":
            if self._breaks(body):
                self.fail("a loop that runs at most once has no break")
            return self.strided_once(st)
        if init.op != "decl" or init.type not in ("int", "uint", "long") or not init.kids:
            self.fail("a loop declares its counter: for (int k = start; ...")
        name = init.value[0]
        with self.full():
            start = self.value(init.kids[0])
        counter = cond.kids[0] if cond.op == "binary" else cond
        while counter.op == "convert" and counter.type in ("int", "uint", "long"):
            counter = counter.kids[0]
        if self.lane is not None and not (
                cond.op == "binary" and cond.value in ("<", "<=") and counter.op == "var" and counter.value == name
                and step.op == "assign" and step.value == "+=" and step.kids[0].op == "var"
                and step.kids[0].value == name):
            return self.stepped(name, init.type, start, cond, step, body)
        if cond.op != "binary" or cond.value not in ("<", "<=") or counter.op != "var" or counter.value != name:
            self.fail("a loop runs while its counter is below a bound: k < n")
        if (step.op != "assign" or step.value != "+=" or step.kids[0].op != "var"
                or step.kids[0].value != name):
            self.fail("a loop advances its counter by a constant: k++ or k += c")
        stride = _constant(self.value(step.kids[1]))
        if stride is None or stride < 1:
            self.fail("a loop advances its counter by a positive constant")
        stop = self.value(cond.kids[1])
        if isinstance(start, _Signed) or isinstance(stop, _Signed):
            self.fail("a subtraction may go below zero, and a loop bound is a natural number")
        if cond.value == "<=":
            stop = ipoly.add(stop, ipoly.const(1))
        self.checked(ipoly.add(stop, ipoly.const(stride)))
        # C tests the bound and adds the step on every iteration; they are read once here,
        # so nothing they mention may change while the loop runs.
        for fixed in {name} | self._names(cond.kids[1]) | self._names(step.kids[1]):
            if self._assigns(body, fixed):
                self.fail(f"{fixed.split('#')[0]} is changed inside the loop whose range it sets")
        a, b = _constant(start), _constant(stop)
        trip = None if a is None or b is None else max(0, -(-(b - a) // stride))
        if trip == 0:
            return                  # C runs no iteration: its start and its bound were read, its body is not
        stores, barrier = self._effects(body)
        lane_start = None
        if not stores and not barrier and trip is None and a is None and b is not None and self.lane is None \
                and start == self.env["%lane"] and math.prod(self.bdims[1:]) == 1:
            # `for (i = threadIdx.x; i < n; i += s)` that stores nothing: thread t runs the iterations
            # t, t + s, ... below n, ceil((n - t) / s) of them. Where that is one number for every lane of the
            # block, every thread runs that many, from its own start (n = q * s + r: r is 0, or at least the
            # block); where it is not, the threads run different numbers of iterations and this is not read.
            counts = {max(0, -(-(b - lane) // stride)) for lane in range(self.block)}
            if len(counts) == 1:
                trip, lane_start = counts.pop(), start
                if trip == 0:
                    return
        if stores and trip is None and self.whole() is not None and start == self.env["%lane"]:
            if self._calls_in(init.kids[0]):
                # The start is read again in the split position: a call in it would run twice.
                self.fail("a loop that strides from the lane starts at a value that calls a function")
            self.split()                    # each block strides over its own lanes
            with self.full():
                start = self.value(init.kids[0])
        if barrier:
            if self.lane is not None:
                self.fail("a kernel with warp shuffles is read lane by lane, without barriers")
            return self.phased_loop(name, a, stride, trip, body, top)
        saved = self.snapshot()
        try:
            if self._breaks(body):
                raise _Unroll("a loop with a break is read iteration by iteration")
            if self.lane is not None:
                raise _Unroll("a lane's loops are read as they run")
            if self.L.unroll and not stores and trip is not None and trip <= SHORT:
                raise _Unroll("read iteration by iteration, as it runs")
            if lane_start is not None:
                self.sum_loop(name, lane_start, stride, trip, body, stop)
            elif stores and any(isinstance(self.env.get(t), Expr) for t in self._targets(body)):
                self.carried_loop(name, a, stride, trip, body)      # refused until this rule: see `assign`
            elif stores:
                self.domain_loop(name, start, stop, stride, trip, body)
            elif self._indexes_an_array(body, name):
                try:
                    self.each_loop(name, a, stride, trip, body)
                except Reject as reason:
                    # Not a loop that writes every element at its counter, as far as this
                    # reading goes. Iteration by iteration it is read as it runs.
                    raise _Unroll(str(reason)) from None
            else:
                self.sum_loop(name, a, stride, trip, body, stop)
        except _Unroll as reason:
            if trip is None or trip > UNROLL:
                self.restore(saved)
                if lane_start is None and not stores and trip is not None and any(
                        isinstance(self.env.get(t), Expr) for t in self._targets(body)):
                    # A long loop that stores nothing and carries floats, as a running maximum
                    # and sum do: read as recurrences, of which the floats hold the last rows.
                    return self.carried_loop(name, a, stride, trip, body)
                raise Reject(f"{reason} (and the loop is too long to execute iteration by iteration)") from None
            self.restore(saved)
            for k in range(trip):
                self.env[name] = ipoly.const(a + k * stride) if lane_start is None else self.checked(
                    ipoly.add(lane_start, ipoly.const(k * stride)))
                self.frames[-1].local.add(name)
                self.nested += 1
                self.iterating.append((id(body), k))
                self.breakable.append(len(self.frames))
                try:
                    self.block_(body)
                finally:
                    self.breakable.pop()
                    self.iterating.pop()
                self.nested -= 1
                if self.broke:
                    self.broke = False
                    break
            self.env.pop(name, None)
            self.frames[-1].local.discard(name)

    def stepped(self, name, ctype, start, cond: Node, step: Node, body: Node):
        """A loop in a lane's own run whose counter is not `k += c` below a bound: the counter starts at a
        number a, is stepped by `*= c`, `/= c`, `<<= c`, `>>= c`, `+= c`, `-= c`, `++`, `--` or `= k op c` (c a
        number), and the loop runs while `k < b`, `k <= b`, `k > b`, `k >= b` or `k != b` (b a number, on either
        side). The counter takes the values a, a op c, ... that pass the test, which are worked out here in C's
        own integer arithmetic, and the body is read for each, as it runs: the butterfly of a warp shuffle,
        `for (int m = 1; m < 32; m *= 2)` or `for (int m = 16; m > 0; m >>= 1)`, is the case this is for. Read
        exactly or refused: the values stay in 0..INT_MAX (a negative or unsigned-wrapping counter, one that
        passes INT_MAX, a shift by 31 or more and a division by 0 are undefined or not natural numbers), the loop
        ends within 64 iterations, and nothing the bound or the step mentions changes in the body (they are read
        once). A counter that is not an int, an unsigned or a long, a step or a bound that is not an integer
        constant, and any other form of test or of step are refused, naming the part."""
        def bare(n: Node) -> Node:
            while n.op == "convert" and n.type in clang._INTS and n.kids[0].type in clang._INTS:
                n = n.kids[0]
            return n

        def counter(n: Node) -> bool:
            n = bare(n)
            return n.op == "var" and n.value == name
        if cond.op != "binary" or cond.value not in ("<", "<=", ">", ">=", "!="):
            self.fail("a loop in a lane runs while its counter is <, <=, > or >= a number, or is not one (!=)")
        mirror = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "!=": "!="}
        if counter(cond.kids[0]):
            relation, bound = cond.value, bare(cond.kids[1])
        elif counter(cond.kids[1]):
            relation, bound = mirror[cond.value], bare(cond.kids[0])
        else:
            self.fail("a loop in a lane compares its own counter with a number")
        if bound.type not in clang._INTS or name in self._names(bound):
            self.fail("the bound of a loop in a lane is an integer number that is not its counter")
        if step.op != "assign" or step.kids[0].op != "var" or step.kids[0].value != name:
            self.fail("a loop in a lane steps its counter: k op= c for + - * / << >>, k++, k--, or k = k op c")
        how, amount = step.value, bare(step.kids[1])
        if how == "=":
            if amount.op != "binary" or amount.value not in ("+", "-", "*", "/", "<<", ">>") or not counter(amount.kids[0]):
                self.fail("a loop in a lane steps its counter: k op= c for + - * / << >>, k++, k--, or k = k op c")
            how, amount = amount.value + "=", bare(amount.kids[1])
        if amount.type not in clang._INTS or name in self._names(amount):
            self.fail("the step of a loop in a lane is an integer number")
        # C compares as unsigned when either side is: `int i; i >= 0u` is always true, and a counter below zero is a
        # huge number there (`bare` has stripped the conversion that says so)
        unsigned = ctype == "uint" or any(k.type == "uint" for k in cond.kids)
        a, stop, c = _constant(start), _constant(self.value(bound)), _constant(self.value(amount))
        if a is None or stop is None or c is None:
            self.fail("a loop in a lane starts, steps and stops at numbers that are known (natural numbers)")
        if (how == "/=" and c < 1) or (how in ("<<=", ">>=") and not 0 <= c <= 30):
            self.fail("a loop in a lane divides its counter by a positive number, or shifts it by 0 to 30")
        advance = {"+=": lambda v: v + c, "-=": lambda v: v - c, "*=": lambda v: v * c, "/=": lambda v: v // c,
                   "<<=": lambda v: v << c, ">>=": lambda v: v >> c}[how]
        holds = {"<": lambda v: v < stop, "<=": lambda v: v <= stop, ">": lambda v: v > stop,
                 ">=": lambda v: v >= stop, "!=": lambda v: v != stop}[relation]
        for fixed in {name} | self._names(bound) | self._names(amount):
            if self._assigns(body, fixed):
                self.fail(f"{fixed.split('#')[0]} is changed inside the loop whose range it sets")
        values, v = [], a
        while holds(v):
            if v < 0 or v > INT_MAX:
                self.fail("the counter of a loop in a lane stays a natural number below INT_MAX while the loop runs")
            values.append(v)
            if len(values) > UNROLL:
                self.fail("a loop in a lane runs more than 64 iterations, or does not end: it is read iteration by "
                          "iteration")
            v = advance(v)
            if v > INT_MAX or (v < 0 and (ctype != "int" or unsigned)):
                self.fail("the counter of a loop in a lane may overflow int, or goes below zero where the test is "
                          "unsigned")
        for k, v in enumerate(values):
            self.env[name] = ipoly.const(v)
            self.frames[-1].local.add(name)
            self.nested += 1
            self.iterating.append((id(body), k))
            self.breakable.append(len(self.frames))
            try:
                self.block_(body)
            finally:
                self.breakable.pop()
                self.iterating.pop()
            self.nested -= 1
            if self.broke:
                self.broke = False
                break
        self.env.pop(name, None)
        self.frames[-1].local.discard(name)

    def strided_once(self, st: Node):
        """The grid-stride loop of CUDA's own macro, `for (int i = t; t < n; t += s, i = t) body`,
        where the counter `t` is another variable than the one the body sees, when it runs at most
        once: s is at least n, so for a thread that starts below n (t >= 0) the next value t + s
        is not. It is then `if (t < n) { int i = t; body }`. Read that way it needs `t` and `s`
        to mean what they say: t is an integer local, the body does not assign t, and s and n are
        constants. `t` has no value after the loop (it holds t + s or t, depending on the thread),
        and reading it there is refused."""
        init, cond, step, body = st.kids
        why = "a loop with a comma in its increment is `for (int i = t; t < n; t += s, i = t)`, run at most once (s >= n)"

        def bare(n: Node) -> Node:
            while n.op == "convert" and n.type in ("int", "uint", "long"):
                n = n.kids[0]
            return n

        first, second = step.kids
        if (init.op != "decl" or init.type not in ("int", "long") or len(init.kids) != 1 or bare(init.kids[0]).op != "var"
                or cond.op != "binary" or cond.value != "<" or bare(cond.kids[0]).op != "var"
                or first.op != "assign" or first.value != "+=" or first.kids[0].op != "var"
                or second.op != "assign" or second.value != "=" or second.kids[0].op != "var"
                or bare(second.kids[1]).op != "var"):
            self.fail(why)
        t, i = bare(cond.kids[0]).value, init.value[0]
        if (bare(init.kids[0]).value != t or first.kids[0].value != t or second.kids[0].value != i
                or bare(second.kids[1]).value != t or t == i or self.env.get(t) is None
                or not isinstance(self.env[t], dict) or t not in self.frames[-1].local
                or self._assigns(body, t) or bare(cond.kids[0]).type not in ("int", "long")):
            self.fail(why)
        n, s = _constant(self.value(cond.kids[1])), _constant(self.value(first.kids[1]))
        if n is None or s is None or s < n or n < 0:
            self.fail(why + ": s and n are constants")
        self.checked(ipoly.add(self.env[t], ipoly.const(s)))
        then = Node("block", kids=(Node("decl", init.type, init.value, init.kids), body))
        self.branch(Node("if", kids=(cond, then)), False)
        self.env[t] = _UNSET

    def phased_loop(self, name, start, stride, trip, body: Node, top: bool):
        """A loop with barriers inside: `for (tile ...) { load a tile; __syncthreads();
        use it; __syncthreads(); }`.

        The loop is read once, for an iteration that stands for all of them, as a kernel
        is read for one thread. Its counter is an index variable. `__shared__` memory
        stored in the body is rewritten by every iteration, so it has the counter as an
        axis, as shared memory in a launch of several blocks has the block: an iteration
        reads only what the same iteration stored. A float declared outside and
        accumulated in the body (`acc += e`) is a sum over the counter.

        What makes that reading sound: every thread runs the same iterations (the loop is
        at the top level of the kernel, between constants), the barriers are at the top
        level of the body, and the body ends with one. So a value stored in one phase of
        iteration t is read in a later phase of iteration t, and iteration t + 1 stores
        nothing before every thread has finished reading."""
        if not top or self.nested or not self.uniform:
            self.fail("a loop with __syncthreads() inside is at the top level of the kernel, where every "
                      "thread runs it")
        if self.phased is not None or trip is None:
            self.fail("a loop with __syncthreads() inside runs between constants")
        if trip < 1:
            self.fail("a loop needs at least one iteration")
        statements = list(body.kids) if body.op == "block" and body.value is None else [body]
        if not statements or statements[-1].op != "sync":
            self.fail("a loop with __syncthreads() inside ends its body with one, so that no iteration "
                      "overwrites memory another thread is still reading")
        targets = sorted(self._targets(body))
        frame = self.frames[-1]
        for t in targets:
            if not isinstance(self.env.get(t), Expr) or t not in frame.local:
                self.fail(f"the loop assigns {t.split('#')[0]}, which is not a float declared before it")
        counter = self.variable(trip)
        k = next(iter(counter))[0].name if counter else None
        if k is None:                       # one iteration: nothing is rewritten
            self.fail("a loop with __syncthreads() inside has more than one iteration")
        for t in targets:
            # kept in scope, so that a change of variables inside the loop reaches it
            self.env[f"%start#{t}"] = self.env[t]
            self.env[t] = _POISON
        self.env[name] = self.checked(ipoly.add(ipoly.const(start), ipoly.mul(counter, ipoly.const(stride))))
        self.domain.append(k)
        inner = _Frame("sum", {name}, tiles=True)
        self.frames.append(inner)
        self.phased = k
        self.nested += 1
        declared: list = []
        try:
            for st in statements:
                if st.op == "sync":
                    self.finish()
                else:
                    self.stmt(st, declared)
        except _Unroll as reason:
            raise Reject(f"{reason} (in a loop with __syncthreads() inside)") from None
        finally:
            self.nested -= 1
            self.phased = None
            self.frames.pop()
        for local in declared + [name]:
            self.env.pop(local, None)
        try:
            self.accumulate(inner, k, trip)     # while the counter still has its range
        except _Unroll as reason:
            raise Reject(f"{reason} (in a loop with __syncthreads() inside)") from None
        self.domain = [d for d in self.domain if d != k]
        self.ranges.pop(k, None)
        for t in targets:
            terms = inner.deltas.get(t)
            if not terms:
                self.fail(f"{t.split('#')[0]} is not accumulated in its loop")
            total = terms[0]
            for x in terms[1:]:
                total = Add(total, x)
            self.env[t] = Sum(k, trip, total, self.env.pop(f"%start#{t}"))

    def snapshot(self):
        # An array may be reachable under several names (a pointer to it, a helper's
        # parameter), here and in the functions that called this one. Its elements are
        # saved by object and put back in place, so every name still means the same array.
        arrays = {id(a): (a, list(a), a.at, a.each) for a in self.arrays}
        return (dict(self.env), arrays, dict(self.ranges), list(self.domain), len(self.stores), len(self.loads),
                [(f.kind, set(f.local), {k: list(v) for k, v in f.deltas.items()}, f.counter,
                  {k: list(v) for k, v in f.adds.items()}, set(f.reads), set(f.writes), set(f.carried))
                 for f in self.frames],
                self.nested, self.uniform, self.exited, len(self.L.defs), len(self.reads), len(self.touched))

    def restore(self, saved):
        (env, arrays, ranges, domain, stores, loads, frames, self.nested, self.uniform, self.exited, defs,
         reads, touched) = saved
        self.broke = False
        del self.reads[reads:]
        del self.L.defs[defs:]              # the recurrences of loops read since then: they are read again
        del self.touched[touched:]
        self.env = dict(env)
        for array, elements, at, each in arrays.values():
            array[:] = elements
            array.at, array.each = at, each
        self.ranges, self.domain = dict(ranges), list(domain)
        del self.stores[stores:], self.loads[loads:]
        self.frames = [_Frame(kind, local=set(local), deltas={k: list(v) for k, v in deltas.items()}, counter=counter,
                              adds={k: list(v) for k, v in adds.items()}, reads=set(reads), writes=set(writes),
                              carried=set(carried))
                       for kind, local, deltas, counter, adds, reads, writes, carried in frames]

    @staticmethod
    def _breaks(body: Node) -> bool:
        """Whether a `break` of this loop is in its body: not one of an inner loop, which leaves that loop."""
        stack = [body]
        while stack:
            n = stack.pop()
            if n.op == "break":
                return True
            if n.op in ("block", "if"):
                stack.extend(k for k in n.kids if isinstance(k, Node))
        return False

    def _effects(self, body: Node) -> tuple[bool, bool]:
        """Whether a statement may store into a buffer, and whether it holds a barrier. The functions it calls are
        looked into, with the names in them that are the thread's own arrays: the ones it declares, and the
        parameters that are given an array of the thread's own."""
        stores = barrier = False
        work = [(body, None)]       # a body, and the names in it of the thread's own arrays (None: this scope)
        seen = set()
        while work:
            tree, given = work.pop()
            arrays = self._arrays(tree)

            def mine(v: Node) -> bool:
                if v.op != "var":
                    return False
                return (isinstance(self.env.get(v.value), _Array) if given is None else v.value in given) or v.value in arrays

            stack = [tree]
            while stack:
                n = stack.pop()
                if not isinstance(n, Node):
                    continue
                if n.op == "sync":
                    barrier = True
                elif n.op == "assign" and n.kids[0].op != "var":
                    # An element, a field, or `*p`. What it is a part of decides: a struct the
                    # thread declared (or was passed by reference: a reference names no buffer)
                    # is the thread's own, and so is an array of its own; anything reached
                    # through another pointer may be a buffer.
                    base = n.kids[0]
                    while base.op in ("member", "decay") or (base.op == "index" and base.kids[0].op == "decay"):
                        base = base.kids[0]
                    if base.op == "index":
                        base = base.kids[0]
                    own = base.op == "var" and base.type.startswith("struct ") and not base.type.endswith("*")
                    if not own and not mine(base):
                        stores = True
                elif n.op == "call" and n.kids and n.kids[0].op == "user":
                    fn = self.L.unit.functions[n.value]
                    params = fn.kids[:-1]
                    handed = frozenset(p.value for p, a in zip(params, n.kids[1:]) if mine(a))
                    if (n.value, handed) not in seen:
                        seen.add((n.value, handed))
                        work.append((fn.kids[-1], handed))
                stack.extend(n.kids)
        return stores, barrier

    @staticmethod
    def _arrays(body: Node) -> set:
        out, stack = set(), [body]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "decl" and n.type.startswith("float[") and not n.value[1]:
                    out.add(n.value[0])
                stack.extend(n.kids)
        return out

    @staticmethod
    def _names(e: Node) -> set:
        out, stack = set(), [e]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "var":
                    out.add(n.value)
                stack.extend(n.kids)
        return out

    @staticmethod
    def _assigns(body: Node, name: str) -> bool:
        stack = [body]
        while stack:
            n = stack.pop()
            if isinstance(n, Node):
                if n.op == "assign" and n.kids[0].op == "var" and n.kids[0].value == name:
                    return True
                stack.extend(n.kids)
        return False

    def substitute(self, m: dict):
        """Rewrite the variables of `m` in everything the thread holds."""
        def poly(p):
            return self.checked(ipoly.poly(core.subst_i(ipoly.expr(p), m), self.hi))

        copies: dict[int, _Array] = {}

        def one(v):
            if isinstance(v, dict):
                return poly(v)
            if isinstance(v, _Signed):
                return _Signed(poly(v.pos), poly(v.neg))
            if isinstance(v, Expr):
                return self.tidy(core.subst(v, m))
            if isinstance(v, warp.Reduced):
                return warp.Reduced(self.tidy(core.subst(v.expr, m)))
            if isinstance(v, warp.Fold):
                return warp.Fold(v.op, tuple(one(x) for x in v.leaves))
            if isinstance(v, warp.Shfl):
                return warp.Shfl(one(v.value))
            if isinstance(v, _Address):
                return _Address(one(v.where))
            if isinstance(v, _Pointer):
                # a table entry may name its rank by the thread's variables: they change too
                rank = None if v.rank is None else tuple(core.subst_i(c, m) for c in v.rank)
                return _Pointer(v.buffer, poly(v.offset), v.const, rank)
            if isinstance(v, _Array):
                if id(v) not in copies:     # one copy, whichever names reach the array
                    copies[id(v)] = _Array((None if x is None else one(x) for x in v), v.uid, v.home, v.at,
                                           None if v.each is None else one(v.each))
                    copies[id(v)].align = v.align
                    self.arrays.append(copies[id(v)])
                return copies[id(v)]
            if isinstance(v, _Cells):
                return _Cells(one(v.array), v.start)
            return v

        self.env = {k: one(v) for k, v in self.env.items()}
        for frame in self.frames:           # terms already collected for the sums being read
            frame.deltas = {k: [one(x) for x in terms] for k, terms in frame.deltas.items()}
            frame.adds = {k: [(where, one(x)) for where, x in terms] for k, terms in frame.adds.items()}

    def terms(self) -> list:
        """The terms the enclosing sums have collected so far, frame by frame."""
        return [({k: list(v) for k, v in f.deltas.items()}, {k: list(v) for k, v in f.adds.items()})
                for f in self.frames]

    def untouched(self, saved: list):
        """Put back the terms collected before a branch or a loop over the thread's values.
        `narrowed`, `shift` and `domain_loop` rewrite the thread's variables in everything it
        holds, these terms included; that rewriting holds only inside, and the terms were
        collected for every thread. Terms added inside are kept as they are."""
        for frame, (deltas, adds) in zip(self.frames, saved):
            for k, old in deltas.items():
                frame.deltas[k][:len(old)] = old
            for k, old in adds.items():
                frame.adds[k][:len(old)] = old

    def domain_loop(self, name, start, stop, stride, trip, body):
        """A loop around stores: its counter tells the executions apart."""
        outer_env, outer_ranges, outer_domain = dict(self.env), dict(self.ranges), list(self.domain)
        outer_terms = self.terms()
        limit = _constant(stop)
        atom = next(iter(start))[0] if len(start) == 1 and next(iter(start.values())) == 1 and len(next(iter(start))) == 1 else None
        if trip is not None:
            if trip == 0:
                return
            counter = self.variable(trip)
            self.domain += [a.name for m in counter for a in m]
            value = ipoly.add(start, ipoly.mul(counter, ipoly.const(stride)))
        elif (isinstance(atom, IVar) and atom.name in self.domain and self.ranges[atom.name] == stride
              and limit is not None):
            # for (j = t; j < n; j += T), with t ranging over T: thread t takes every j that
            # leaves remainder t, so (t, iteration) and j below n correspond one to one.
            if limit == 0:
                return
            counter = self.variable(limit)
            j = [a.name for m in counter for a in m]
            self.domain = [v for v in self.domain if v != atom.name] + j
            del self.ranges[atom.name]
            residue = ipoly.poly(IBin("%", ipoly.expr(counter), IConst(stride)), self.hi) if j else {}
            self.substitute({atom.name: ipoly.expr(residue)})
            value = counter
        else:
            self.fail("a loop around stores runs between constants, or strides from the thread's own index")
        self.env[name] = self.checked(value)
        self.frames.append(_Frame("domain", {name}))
        self.nested += 1
        try:
            self.block_(body)
        finally:
            self.nested -= 1
            self.frames.pop()
        self.env, self.ranges, self.domain = outer_env, outer_ranges, outer_domain
        self.untouched(outer_terms)

    def carried_loop(self, name, start, stride, trip, body):
        """A loop around stores that carries floats from one iteration to the next:
        `float s = 0.0f; for (int t = 0; t < n; t++) { s += x[...]; out[...] = s; }`.

        The loop is read once, for an iteration k that stands for all of them. On entry
        each carried float is an unknown, the value the iteration before left in it; at the
        end of the body it is an expression of that unknown, of k and of what the thread
        loads. That is a recurrence (`core.Scan`): a tensor with a row for every iteration
        and one more, over the variables that tell the threads apart. Row 0 is what the
        float held before the loop, row k + 1 is the body's expression read over row k,
        and the last row is what it holds after the loop. Whatever else the body computes
        or stores reads the unknown as row k of that tensor, like any other tensor.

        What makes that reading sound. The float is the thread's own, so only the
        thread's own statements change it, in order. Every iteration runs for every thread
        that reaches the loop: the bounds are constants. A float is assigned only at the
        top level of the body, where `assign` lets it be, so every iteration assigns it the
        same way: under a condition on the thread, in a sum, in a loop around stores inside
        this one, the assignment is refused. Nothing else passes from one iteration to the
        next: an integer, a pointer or a thread's own array changed in the body is refused
        where it is changed, and memory the loop stores is not read in the same phase.
        The update of one carried float may read another, in one direction only: a running
        sum rescaled by a running maximum reads the maximum, which reads nothing back. Each is
        then a recurrence whose step reads its own row before and the rows of those it reads,
        defined before it; floats that read each other both ways are refused. A loop that
        stores nothing and carries floats is read the same way when it is too long to be
        executed iteration by iteration."""
        if trip is None:
            self.fail("a loop that carries a value from one iteration to the next runs between constants")
        if trip < 2:
            raise _Unroll(f"{self.who}: a loop of one iteration")      # executed as it stands
        if self.carrying is not None or self.phased is not None or self.summing:
            self.fail("a loop that carries a value is not inside another such loop, a sum or a loop over tiles")
        if self.L.mesh:
            self.fail("a loop that carries a value from one iteration to the next is not read on several GPUs yet")
        frame = self.frames[-1]
        floats = [t for t in sorted(self._targets(body)) if isinstance(self.env.get(t), Expr)]
        for t in floats:
            if t not in frame.local:
                self.fail(f"{t.split('#')[0]} is carried through a loop, and declared outside the loop or the "
                          "branch around it")
        counter = self.variable(trip)
        k = next(iter(counter))[0].name
        # The thread's place among those that reach the loop: the row-major position of the
        # variables that tell them apart. It is kept with the thread's variables, so a change
        # of variables inside the loop (a position taken apart at a store) rewrites it too.
        entry = [(v, self.ranges[v]) for v in self.domain]
        self.env[_PLACE] = self._row_major(entry)
        marks = {t: Read(f"{_MARK}{i}", ()) for i, t in enumerate(floats)}
        for t in floats:
            self.env[f"%before#{t}"] = self.env[t]      # in scope, so a change of variables reaches it
            self.env[t] = marks[t]
        self.env[name] = self.checked(ipoly.add(ipoly.const(start), ipoly.mul(counter, ipoly.const(stride))))
        self.domain.append(k)
        first = len(self.stores)
        self.frames.append(_Frame("domain", {name}, carried=set(floats)))
        self.nested += 1
        self.carrying, self.places = k, []
        try:
            self.block_(body)
        except _Unroll as reason:
            raise Reject(f"{reason} (in a loop that carries a value from one iteration to the next)") from None
        finally:
            self.nested -= 1
            self.frames.pop()
            self.carrying = None
        places, self.places = dict(self.places), []
        self.env.pop(name, None)
        # The variables that tell the threads apart now. They may be other variables than on
        # entry (digits of a position), naming the same threads in the same order.
        inner = [(v, self.ranges[v]) for v in self.domain if v != k]
        if (self.env.pop(_PLACE) != self._row_major(inner)
                or core._size(n for _, n in inner) != core._size(n for _, n in entry)):
            self.fail("the variables that tell the threads apart are regrouped inside a loop that carries a value")
        # The axes of the recurrences after the row: the variables that tell the threads apart.
        # Where that is one position and the carried values take it apart with / and %, its
        # digits are the axes instead, as for private memory (`_digits`): any layout of the
        # threads is a correct one, and this one lets a read at `b * 4 + c` be a read at (b, c).
        axes, sizes, digits = [v for v, _ in inner], tuple(n for _, n in inner), {}
        if len(inner) == 1:
            for t in floats:
                for held in (self.env[t], self.env[f"%before#{t}"]):
                    layout = _digits(Def("_", (axes[0],), sizes, held))
                    if layout is not None and not digits:
                        names_ = [self.L.fresh() for _ in layout]
                        digits = {axes[0]: core.flat_index(tuple(IVar(v) for v in names_), layout)}
                        whole, axes, sizes = IVar(axes[0]), names_, layout
        ranges = dict(zip(axes, sizes))
        here = tuple(IVar(v) for v in axes)                 # in a definition: its own indices
        mine = core.unflat_index(whole, sizes) if digits else here       # in the thread's variables: its place
        shape = (trip + 1, *sizes)
        # Which carried floats the update of each reads (as they were on entry to the
        # iteration, or as updated before it in the body): those are defined first.
        reads = {t: {u for u in floats if u != t and marks[u].tensor in set(core.reads_of(self.env[t]))}
                 for t in floats}
        order: list = []
        while len(order) < len(floats):
            ready = [t for t in floats if t not in order and reads[t] <= set(order)]
            if not ready:
                cycle = sorted(t.split("#")[0] for t in floats if t not in order)
                self.fail(f"the updates of {', '.join(cycle)} read each other in a loop that carries them")
            order.extend(ready)
        names = {}
        for t in order:
            names[t] = self.L.private(t.split("#")[0])
        for t in order:
            step, base = self.env[t], self.env.pop(f"%before#{t}")
            if _MARKED(base):
                self.fail(f"{t.split('#')[0]} is carried through two loops at once")
            rows = {marks[u].tensor: Read(names[u], (IVar(k), *here)) for u in reads[t]}
            step = core.subst(_unmark(step, {marks[t].tensor: core.Prev(here), **rows}), digits)
            body_ = core.Scan(_tidy(core.subst(base, digits), ranges, self.L.bounds, self.who),
                              _tidy(step, {**ranges, k: trip}, self.L.bounds, self.who))
            self.L.defs.append(Def(names[t], (k, *axes), shape, body_))
        # What the body stored reads each unknown as row k of its tensor, at the thread's
        # own place: in the variables the store was recorded under, which may be older ones.
        for number in range(first, len(self.stores)):
            st = self.stores[number]
            if not digits and places[number] == self._row_major([(v, n) for v, n in st.domain if v != k]):
                at = tuple(IVar(v) for v, _ in st.domain if v != k)
            else:
                at = core.unflat_index(ipoly.expr(places[number]), sizes)
            rows = {marks[t].tensor: Read(names[t], (IVar(k), *at)) for t in floats}
            st.value = _tidy(_unmark(st.value, rows), dict(st.domain), self.L.bounds, self.who)
        self.domain = [d for d in self.domain if d != k]
        del self.ranges[k]
        for t in floats:
            self.env[t] = self.tidy(Read(names[t], (IConst(trip), *mine)))

    @staticmethod
    def _row_major(variables) -> dict:
        """The row-major position of variables with the given ranges, as a polynomial."""
        position, stride = {}, 1
        for v, n in reversed(list(variables)):
            position = ipoly.add(position, {(IVar(v),): stride})
            stride *= n
        return position

    def sum_loop(self, name, start, stride, trip, body, stop=None):
        """A loop that only accumulates is a sum, or a maximum.

        Between constants it has a fixed number of terms. From a constant a, in steps of
        one, to a bound set by the thread's position or by the counters of the loops around
        it (`for (int j = 0; j < t + 1; j++)`), it has a varying number: every thread adds
        its own `stop - a` terms, and none where its bound is a. C runs no iteration where
        the bound is below the start, so the difference has to be a natural number for
        every thread. The counter is read once, as a variable below the largest number of
        terms any thread has, so every load a thread could make is shown in bounds."""
        size = trip
        if trip is None:
            if stop is None or start is None or stride != 1:
                self.fail("a loop that accumulates runs between constants, or from a constant in steps of 1 up "
                          "to a bound set by the thread")
            try:
                count = _sub(stop, ipoly.const(start), self.who)
            except Reject:
                self.fail(f"a loop from {start} up to a bound set by the thread, which may be below {start}")
            trip = self.upper(count)            # the longest loop any thread runs
            if trip < 1:
                return                          # no thread runs an iteration: the loop does nothing
            size = core.literal(ipoly.expr(count))
        elif trip < 1:
            self.fail("a loop needs at least one iteration")
        elif trip == 1:
            raise _Unroll(f"{self.who}: a loop of one iteration")
        targets = sorted(self._targets(body))
        frame = self.frames[-1]
        for t in targets:
            # an accumulator of a loop around this one is poisoned here, and is still a float
            if not isinstance(self.env.get(t), Expr) and self.env.get(t) is not _POISON:
                raise _Unroll(f"{self.who}: the loop assigns {t}, which is not a float with a value")
        if isinstance(size, int):
            counter = self.variable(trip)
            k = next(iter(counter))[0].name
        else:
            # A varying number of terms, at most `trip`. Where that is 1 the counter is 0 for
            # the one thread that runs an iteration, and the sum still has one term or none.
            k = self.L.fresh()
            self.ranges[k] = trip
            counter = {(IVar(k),): 1} if trip > 1 else {}
        # What each accumulator held before the loop stays in scope under its own key, so
        # that a change of variables while the loop is read reaches it as well.
        start_of = {t: f"%start{len(self.frames)}#{t}" for t in targets}
        for t in targets:
            self.env[start_of[t]] = self.env[t]
            self.env[t] = _POISON
        first = start if isinstance(start, dict) else ipoly.const(start)       # a lane loop starts at the thread's lane
        self.env[name] = self.checked(ipoly.add(first, ipoly.mul(counter, ipoly.const(stride))))
        inner = _Frame("sum", {name})
        maximum = self._maximum(body, targets)
        self.frames.append(inner)
        self.nested += 1
        self.summing += 1
        try:
            if maximum is not None:
                declared = []
                for st in maximum[0]:
                    self.stmt(st, declared)
                term = self.value(maximum[1])
                for local in declared:
                    self.env.pop(local, None)
            else:
                self.block_(body)
        finally:
            self.summing -= 1
            self.nested -= 1
            self.frames.pop()
        self.accumulate(inner, k, size)     # while the counter still has its range: the terms mention it
        del self.ranges[k]
        self.env.pop(name, None)
        for t in targets:
            before = self.env[t] = self.env.pop(start_of[t])
            if maximum is not None:
                if t not in frame.local:
                    self.fail("a max accumulator is initialized in the scope around its loop")
                self.env[t] = core.Max(k, size, term, before)
                continue
            terms = inner.deltas.get(t)
            if not terms:
                raise _Unroll(f"{self.who}: {t} is not accumulated in its loop")
            total = terms[0]
            for x in terms[1:]:
                total = Add(total, x)
            if t in frame.local:
                self.env[t] = Sum(k, size, total, before)
            elif frame.kind == "sum":
                frame.deltas.setdefault(t, []).append(Sum(k, size, total))
            else:
                self.fail(f"{t} accumulates across a loop around stores")

    def _targets(self, body: Node) -> set:
        """The variables a loop body assigns without declaring them."""
        assigned, declared, stack = set(), set(), [body]
        while stack:
            n = stack.pop()
            if not isinstance(n, Node):
                continue
            if n.op == "assign" and n.kids[0].op == "var":
                assigned.add(n.kids[0].value)
            elif n.op == "decl":
                declared.add(n.value[0])
            stack.extend(n.kids)
        return assigned - declared

    def _indexes_an_array(self, body: Node, counter: str) -> bool:
        """Whether a statement of the loop writes a thread's own array at an index that
        mentions the loop's counter."""
        stack = [body]
        while stack:
            n = stack.pop()
            if not isinstance(n, Node):
                continue
            if n.op == "assign" and n.kids[0].op == "index":
                base, index = n.kids[0].kids
                if (base.op == "var" and (isinstance(self.env.get(base.value), _Array) or base.value in self._arrays(body))
                        and counter in self._names(index)):
                    return True
            stack.extend(n.kids)
        return False

    def each_loop(self, name, start, stride, trip, body):
        """A loop that writes a thread's own array at its counter: `for (int a = 0; a < 4;
        a++) x[a] = ...`. It is read once, for any value of the counter, and the array is
        then one expression of the position. That is sound when the iterations do not
        depend on each other, which `write`, `touch` and `assign` see to: every element is
        written by exactly one combination of the counters, the loop reads no array it
        writes, and it assigns no float or integer declared outside it."""
        if trip is None:
            self.fail("a loop that writes a thread's own array runs between constants")
        if trip < 2:
            raise _Unroll(f"{self.who}: a loop of at most one iteration")
        counter = self.variable(trip)
        k = next(iter(counter))[0].name
        self.env[name] = self.checked(ipoly.add(ipoly.const(start), ipoly.mul(counter, ipoly.const(stride))))
        self.frames.append(_Frame("each", {name}, counter=k))
        self.nested += 1
        try:
            self.block_(body)
        finally:
            self.nested -= 1
            self.frames.pop()
        del self.ranges[k]
        self.env.pop(name, None)

    @staticmethod
    def _maximum(body: Node, targets):
        """For a loop that ends in `s = fmaxf(s, e);` and assigns nothing else
        outside itself: the statements before it, and e."""
        statements = list(body.kids) if body.op == "block" and body.value is None else [body]
        while len(statements) == 1 and statements[0].op == "block" and statements[0].value is None:
            statements = list(statements[0].kids)
        if not statements or len(targets) != 1:
            return None
        *before, st = statements
        if st.op != "assign" or st.value != "=":
            return None
        target, source = st.kids
        if (target.op != "var" or target.value != targets[0] or source.op != "call" or source.value != "fmaxf"
                or source.kids[0].op != "builtin"):
            return None
        a, e = source.kids[1], source.kids[2]
        if a.op != "var" or a.value != target.value or _Kernel._assigns(Node("block", kids=tuple(before)), target.value):
            return None
        return before, e

    # -- branches ------------------------------------------------------------

    def branch(self, st: Node, top: bool):
        cond, then, *other = st.kids
        other = other[0] if other else None
        tail, self.tail = self.tail, False
        try:
            with self.full():
                verdict = self.decide(self.condition(cond))
        except _Split:
            if self._calls_in(cond):
                # The condition is read again in the split position: a call in it would run twice.
                self.fail("a condition on the lane or the block of a thread calls a function")
            self.split()
            with self.full():
                verdict = self.decide(self.condition(cond))
        except Reject as undecided:
            if (type(undecided) is not Reject or not self._pure(cond) or not self._plain(then)
                    or (other is not None and not self._plain(other))):
                raise
            return self.enumerated(cond, then, other, undecided)
        if verdict is True:
            return self.guarded(then, top)
        if verdict is False:
            return self.guarded(other, top) if other is not None else None
        if self._pure(cond) and self._plain(then) and (other is None or self._plain(other)) and (
                self._targets(then) or (other is not None and self._targets(other))):
            # Arms that only assign integer locals, under a condition that splits the threads:
            # every thread's integers are evaluated (`enumerated`), whichever arm it takes.
            return self.enumerated(cond, then, other, Reject(f"{self.who}: the integer is changed inside a loop "
                                                              "around stores or under a condition on the thread"))
        kind, v, c = verdict            # the domain variable v is below c, or not
        n = self.ranges[v]
        if self.lane is not None and tail and top and not self.nested and kind == "below" and other is None:
            # `if (warp < n) { ... }` ending a kernel that is read lane by lane: the warps that fail
            # it do nothing after it, so it is `if (warp >= n) return;` and the rest of the kernel, and
            # what the body writes to arrays declared before it is not read by anything after.
            self.ranges[v] = c
            self.narrowed(v)
            self.uniform = False
            return self.guarded(then, top)
        low, high = (then, other) if kind == "below" else (other, then)
        returns = [self._returns(b) for b in (low, high)]
        if top and not self.nested and (returns[0] or returns[1]) and not (returns[0] and returns[1]):
            # `if (i >= n) return;`: the other threads carry on to the end of the kernel
            keep = high if returns[0] else low
            if returns[0]:
                self.shift(v, c, n)
            else:
                self.ranges[v] = c
                self.narrowed(v)
            self.uniform = False
            if keep is not None:
                self.guarded(keep, top)
            return
        saved = dict(self.env), dict(self.ranges), list(self.domain)
        for body, lower in ((low, True), (high, False)):
            if body is None:
                continue
            terms = self.terms()
            if lower:
                self.ranges[v] = c
                self.narrowed(v)
            else:
                self.shift(v, c, n)
            self.frames.append(_Frame("domain"))
            self.nested += 1
            try:
                self.block_(body)
            finally:
                self.nested -= 1
                self.frames.pop()
            self.env, self.ranges, self.domain = dict(saved[0]), dict(saved[1]), list(saved[2])
            self.untouched(terms)

    @staticmethod
    def _plain(body: Node) -> bool:
        """Whether a branch only assigns integer locals: assignments, nested branches and blocks of them."""
        stack = [body]
        while stack:
            n = stack.pop()
            if n.op == "block" and n.value in (None, "comma"):
                stack.extend(n.kids)
            elif n.op == "if":
                if not _Kernel._pure(n.kids[0]):
                    return False
                stack.extend(k for k in n.kids[1:])
            elif n.op == "assign" and n.kids[0].op == "var" and n.kids[0].type in ("int", "long") \
                    and n.value in ("=", "+=", "-=", "*=") and _Kernel._pure(n.kids[1]):
                continue
            else:
                return False
        return True

    @staticmethod
    def _pure(e: Node) -> bool:
        """An integer expression of constants, variables and operators: every value in it, at
        every depth, is an int, a long, an unsigned int or a bool. A float anywhere (the
        result of `(float)a / b`, an operand of a comparison) makes it another kind of
        expression, which `enumerated` does not read."""
        if e.type not in _ENUMERABLE:
            return False
        if e.op in ("int", "var"):
            return True
        if e.op in ("convert", "unary", "binary", "select"):
            return all(_Kernel._pure(k) for k in e.kids)
        return False

    ENUMERATE = 1 << 14

    def enumerated(self, cond: Node, then: Node, other: Node | None, why: Reject):
        """A branch on a condition that is not a comparison of one index with a constant, whose
        arms only assign integer locals (`if (h_in_max >= 0) { kHmax = kernelHeight - h_in_max / d; }`).
        It is run for every thread: the condition and the arms are evaluated with C's own
        integer arithmetic (signed, `/` and `%` truncating) at every value of the variables the
        integers depend on, which are few (at most ENUMERATE combinations). A local that the arms
        assign has the same value at the end for every thread, or the branch is refused; it
        then holds that value, as if the branch had been taken or not by every thread alike.
        A value is never read as another type: every integer here is an int, and every result
        is checked to stay inside int."""
        targets = sorted(self._targets(then) | (self._targets(other) if other is not None else set()))
        names = set(targets) | self._names(cond) | self._names(then) | (self._names(other) if other is not None else set())
        reads = {}
        for name in names:
            value = self.env.get(name)
            if value is _UNSET and name in targets:
                continue
            if not isinstance(value, (dict, _Signed)) or (name in targets and name not in self.frames[-1].local):
                raise why
            reads[name] = value
        atoms = set()

        def collect(e):
            if isinstance(e, IVar):
                atoms.add(e.name)
            elif isinstance(e, IBin):
                collect(e.a), collect(e.b)
            elif isinstance(e, IRead):
                raise why
        for value in reads.values():
            for part in _parts(value):
                for m in part:
                    for a in m:
                        collect(a)
        variables = sorted(atoms)
        sizes = []
        for v in variables:
            if v not in self.ranges:
                raise why
            sizes.append(self.ranges[v])
        total = 1
        for n in sizes:
            total *= n
        if total > self.ENUMERATE:
            raise why

        def poly_value(p, at):
            return sum(c * _mul(m, at) for m, c in p.items())

        def _mul(m, at):
            out = 1
            for a in m:
                out *= atom_value(a, at)
            return out

        def atom_value(a, at):
            if isinstance(a, IVar):
                return at[a.name]
            if isinstance(a, IConst):
                return a.value
            x, y = atom_value(a.a, at), atom_value(a.b, at)
            if a.op == "+":
                return x + y
            if a.op == "*":
                return x * y
            if y < 1:
                raise why
            return x // y if a.op == "//" else x % y

        def inside(v):
            if not -INT_MAX - 1 <= v <= INT_MAX:
                raise Reject(f"{self.who}: integer arithmetic may overflow int")
            return v

        def evaluate_node(e, c):
            if e.type not in _ENUMERABLE:
                raise why               # a float, or a type the reader gave no meaning here
            if e.op == "int":
                return e.value
            if e.op == "var":
                return c[e.value]
            if e.op == "convert":
                x = evaluate_node(e.kids[0], c)
                if e.type == "bool":
                    return int(x != 0)  # every number but zero is true
                if e.type == "uint" and x < 0:
                    raise why           # wraps around: not read
                return inside(x)
            if e.op == "unary":
                if e.type == "uint" or e.value not in ("-", "!"):
                    raise why
                x = evaluate_node(e.kids[0], c)
                return inside(-x) if e.value == "-" else int(not x)
            if e.op == "select":
                return evaluate_node(e.kids[1], c) if evaluate_node(e.kids[0], c) else evaluate_node(e.kids[2], c)
            a, b = e.kids
            if e.value == "&&":
                return int(bool(evaluate_node(a, c)) and bool(evaluate_node(b, c)))
            if e.value == "||":
                return int(bool(evaluate_node(a, c)) or bool(evaluate_node(b, c)))
            x, y = evaluate_node(a, c), evaluate_node(b, c)
            if e.value in ("<", "<=", ">", ">=", "==", "!="):
                return int({"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "==": x == y, "!=": x != y}[e.value])
            if "uint" in (a.type, b.type, e.type):
                raise why
            if e.value == "+":
                return inside(x + y)
            if e.value == "-":
                return inside(x - y)
            if e.value == "*":
                return inside(x * y)
            if e.value in ("/", "%"):
                if y == 0:
                    raise Reject(f"{self.who}: a division by zero")
                q = abs(x) // abs(y) * (1 if (x < 0) == (y < 0) else -1)       # C truncates toward zero
                return inside(q if e.value == "/" else x - q * y)
            raise why

        def run(body, c):
            if body.op == "block":
                for k in body.kids:
                    run(k, c)
            elif body.op == "if":
                if evaluate_node(body.kids[0], c):
                    run(body.kids[1], c)
                elif len(body.kids) > 2:
                    run(body.kids[2], c)
            else:
                name, op, y = body.kids[0].value, body.value, evaluate_node(body.kids[1], c)
                if op != "=" and name not in c:
                    raise Reject(f"{self.who}: {name} is read before it has a value")
                c[name] = inside(y if op == "=" else c[name] + y if op == "+=" else c[name] - y if op == "-=" else c[name] * y)

        import itertools
        final = {t: set() for t in targets}
        for combo in itertools.product(*(range(n) for n in sizes)):
            at = dict(zip(variables, combo))
            c = {name: poly_value(_parts(v)[0], at) - poly_value(_parts(v)[1], at) for name, v in reads.items()}
            if evaluate_node(cond, c):
                run(then, c)
            elif other is not None:
                run(other, c)
            for t in targets:
                if t not in c:
                    raise Reject(f"{self.who}: {t.split('#')[0]} is read before it has a value")
                final[t].add(c[t])
        for t in targets:
            if len(final[t]) != 1:
                raise Reject(f"{self.who}: the integer {t.split('#')[0]} is changed inside a loop around stores or "
                             "under a condition on the thread: it gets different values in different threads")
            (k,) = final[t]
            if t not in self.frames[-1].local:
                raise Reject(f"{self.who}: {t.split('#')[0]} is assigned in a branch, and is not declared here")
            self.env[t] = ipoly.const(k) if k >= 0 else _Signed({}, ipoly.const(-k))
        return

    def guarded(self, body: Node, top: bool):
        """A branch every thread takes."""
        if body.op == "return" or (body.op == "block" and len(body.kids) == 1 and body.kids[0].op == "return"):
            return self.stmt(body.kids[0] if body.op == "block" else body, [], top and not self.nested)
        if (self.active and self.nested == self.active[-1].entry and body.op == "block" and body.value is None
                and body.kids and body.kids[-1].op == "return" and not body.kids[-1].kids):
            # `{ ...; return; }` in a function: what is before the return runs as a branch every thread takes
            # does, and the function ends after it
            self.nested += 1
            try:
                self.block_(Node("block", kids=body.kids[:-1]))
            finally:
                self.nested -= 1
            self.finished.add(self.active[-1].serial)
            return
        self.nested += 1
        try:
            self.block_(body)
        finally:
            self.nested -= 1

    @staticmethod
    def _returns(body: Node | None) -> bool:
        while body is not None and body.op == "block" and len(body.kids) == 1 and body.value is None:
            body = body.kids[0]
        return body is not None and body.op == "return" and not body.kids

    def narrowed(self, v: str):
        """`v` now has `self.ranges[v]` values; one value is the constant 0."""
        if self.ranges[v] == 1:
            del self.ranges[v]
            self.domain = [d for d in self.domain if d != v]
            self.substitute({v: IConst(0)})
        else:
            self.env = dict(self.env)
            self.substitute({})

    def shift(self, v: str, c: int, n: int):
        """Continue for the values of v from c up: v = c + a new variable."""
        fresh = self.variable(n - c)
        names = [a.name for m in fresh for a in m]
        self.domain = [d for d in self.domain if d != v] + names
        del self.ranges[v]
        self.substitute({v: ipoly.expr(ipoly.add(ipoly.const(c), fresh))})

    def condition(self, e: Node):
        if e.op == "int":
            return ("const", bool(e.value))
        if e.op == "binary" and e.value in ("==", "!=") and e.kids[0].type.endswith("*") and e.kids[1].type.endswith("*"):
            # A pointer is compared with nullptr, and only with that: a pointer the reader holds
            # is a place (a buffer the launcher bound, something of the thread's own, or such a
            # place and a number), which is not null; two places are not compared. A literal
            # `nullptr` is null, so `p != nullptr` and `p == nullptr` are known.
            x, y = self.value(e.kids[0]), self.value(e.kids[1])
            if not (x is _NULL or y is _NULL) or not all(isinstance(v, (_Null, _Pointer, _Cells, _Array)) for v in (x, y)):
                self.fail("a pointer is compared only with nullptr")
            return ("const", (x is y) == (e.value == "=="))
        if e.op == "var" and e.type == "bool":
            k = _constant(self.read(e.value)) if isinstance(self.read(e.value), (dict, _Signed)) else None
            if k is None:
                self.fail("a bool is a constant")
            return ("const", bool(k))
        if e.op == "unary" and e.value == "!":
            return ("not", self.condition(e.kids[0]))
        if e.op == "binary" and e.value in ("&&", "||"):
            return ("and" if e.value == "&&" else "or", self.condition(e.kids[0]), self.condition(e.kids[1]))
        if e.op == "binary" and e.value in ("<", "<=", ">", ">=", "==", "!="):
            a, b = e.kids
            if a.type == "float" and b.type == "float":
                if self.lane is not None:
                    # read lane by lane, an operand may be a fold or what a shuffle handed over: `select` takes
                    # a maximum of them, and `decide` realizes them
                    return ("float", e.value, self.lanes(a), self.lanes(b))
                return ("float", e.value, self.value(a), self.value(b))
            if a.type in ("int", "uint", "long", "bool") and b.type in ("int", "uint", "long", "bool"):
                p, q = self.value(a), self.value(b)
                if isinstance(p, _Signed) or isinstance(q, _Signed):
                    if "uint" in (a.type, b.type):
                        self.fail("an unsigned integer is not compared with one that may be negative")
                    # p - p' op q - q' is p + q' op q + p': natural numbers on both sides
                    (pp, pn), (qp, qn) = _parts(p), _parts(q)
                    p, q = ipoly.add(pp, qn), ipoly.add(qp, pn)
                return ("int", e.value, p, q)
        self.fail("unsupported condition")

    def decide(self, cond):
        """True, False, or a split of one domain variable: ('below' | 'from', v, c)."""
        kind = cond[0]
        if kind == "const":
            return cond[1]
        if kind == "not":
            inner = self.decide(cond[1])
            if isinstance(inner, bool):
                return not inner
            return ("from" if inner[0] == "below" else "below", inner[1], inner[2])
        if kind in ("and", "or"):
            a, b = self.decide(cond[1]), self.decide(cond[2])
            absorbing = kind == "or"
            if a is absorbing or b is absorbing:
                return absorbing
            if isinstance(a, bool):
                return b
            if isinstance(b, bool):
                return a
            self.fail("a condition on the thread compares one index with a constant")
        if kind == "float":
            # A branch on a float is decided only where the real numbers decide it: a value that is positive
            # (`_positive`: an exponential, a sum or product of such) against 0. `v == 0` is then false and
            # `v != 0`, `v > 0`, `v >= 0` true, `v < 0`, `v <= 0` false (and the same with the 0 on the left).
            # What else a float condition is stays a conditional expression, which `select` reads.
            _, op, p, q = cond
            p, q = self.realize(p), self.realize(q)
            zero = Const(0.0)
            if q == zero and _positive(p):
                positive = {"==": False, "!=": True, ">": True, ">=": True, "<": False, "<=": False}
            elif p == zero and _positive(q):
                positive = {"==": False, "!=": True, "<": True, "<=": True, ">": False, ">=": False}
            else:
                self.fail("a branch on a float is read only for a number that is positive (a sum of exponentials) "
                          "compared with 0; any other is written as a conditional expression")
            return positive[op]
        _, op, p, q = cond
        if op in (">", ">="):
            op, p, q = ("<" if op == ">" else "<="), q, p
        # Every atom is a natural number, so a polynomial is at least its constant term.
        lo_p, hi_p, lo_q, hi_q = p.get((), 0), self.upper(p), q.get((), 0), self.upper(q)
        exact_p, exact_q = _constant(p), _constant(q)
        if op == "<":
            if hi_p < lo_q:
                return True
            if lo_p >= hi_q:
                return False
        elif op == "<=":
            if hi_p <= lo_q:
                return True
            if lo_p > hi_q:
                return False
        elif exact_p is not None and exact_q is not None:
            return (exact_p == exact_q) == (op == "==")
        elif hi_p < lo_q or hi_q < lo_p:
            return op == "!="
        # one domain variable against a constant
        def single(x):
            if len(x) == 1:
                (m, c), = x.items()
                if c == 1 and len(m) == 1 and isinstance(m[0], IVar) and m[0].name in self.domain:
                    return m[0].name
            return None
        v, c = single(p), exact_q
        if v is not None and c is not None:
            if op == "<":
                return ("below", v, c)
            if op == "<=":
                return ("below", v, c + 1)
            if c == 0:
                return ("below", v, 1) if op == "==" else ("from", v, 1)
        v, c = single(q), exact_p
        if v is not None and c is not None:
            if op == "<":
                return ("from", v, c + 1)
            if op == "<=":
                return ("from", v, c)
            if c == 0:
                return ("below", v, 1) if op == "==" else ("from", v, 1)
        if self.whole() is not None and any(x in (self.env["%lane"], self.env["%block"]) for x in (p, q)):
            raise _Split(f"{self.who}: a condition on the lane or the block of a thread")
        self.fail("a condition on the thread compares one index with a constant")

    # -- values --------------------------------------------------------------

    def value(self, e: Node):
        op = e.op
        if op == "int":
            # Integers are read as natural numbers, which C's int and unsigned agree with only
            # up to INT_MAX: `int big = 4294967295u;` is -1 on the GPU. Every operation that
            # can grow a number is checked against INT_MAX, and so is every literal.
            if not 0 <= e.value <= INT_MAX:
                self.fail(f"the integer literal {e.value} is past INT_MAX")
            return ipoly.const(e.value)
        if op == "float":
            v = float(np.float32(e.value))
            if not np.isfinite(v) or (v == 0.0) != (e.value == 0.0):
                # a float literal past float's range is inf, or 0, on the GPU: not the number
                self.fail(f"float literal {e.value!r} is outside the float32 range")
            return Const(core.real_literal(v))               # 0.1 and 0.1f both stand for 0.1
        if op in ("member", "deref") or (op == "var" and e.type.startswith("struct ") and e.type[-1] not in "*&"):
            if op == "member" and not self._lvalue(e):
                # a field of a value that has no place, as of what a function returned
                whole, first = self.value(e.kids[0]), e.value[1]
                part = whole[first:first + self.cells(e.type)] if isinstance(whole, _Record) else ()
                if e.type.startswith("struct ") and "[" not in e.type and part:
                    return _Record(part)
                if e.type != "float" or len(part) != 1:
                    self.fail(f"unsupported use of the field {e.value[0]}")
                return part[0]
            return self.fetch(self.place(e), e.type)
        if op in ("addr", "decay"):
            return self.place(e.kids[0])        # a pointer to the struct, or to the array's first element
        if op == "cast" and e.value == "address":
            return self.address(e.kids[0])
        if op == "cast":
            return self.pointer(e.kids[0])      # reinterpret_cast: the same address
        if op == "null":
            return _NULL
        if op == "var":
            return self.realize(self.read(e.value))
        if op == "thread":
            return self.thread(*e.value)
        if op == "inrange":
            # an index of one dimension of an array, which must stay inside that dimension's bound
            k = self.value(e.kids[0])
            if not isinstance(k, dict):
                self.fail("an index of a two-dimensional array is a natural number")
            if self.upper(k) >= e.value:
                self.fail(f"an index of a row of {e.value} elements may reach {self.upper(k)}")
            return k
        if op == "nan":
            self.fail("NaN is no real number: the reader does not evaluate it")
        if op == "inf":
            self.fail("infinity is read as -INF (-1 * INF), the starting value of a maximum")
        if op in ("unary", "binary") and e.type == "float" and any(k.op == "inf" for k in e.kids):
            return self.realize(self.lanes(e))
        if op == "convert":
            a = self.value(e.kids[0])
            if e.type == "float":
                k = _constant(a)
                if k is None:
                    self.fail("only a constant integer is converted to float")
                return Const(float(k))
            if isinstance(a, _Signed) and e.type != "int" and e.type != "long":
                # a negative int made unsigned wraps around to a number of 2^32 or more
                self.fail("a subtraction may go below zero, and an integer that does is not converted to an "
                          f"unsigned integer or a float")
            if isinstance(a, (dict, _Signed)):
                self.checked(a)     # int and unsigned hold the same number only up to INT_MAX
            return a
        if op == "unary":
            a = self.value(e.kids[0])
            if e.type == "float":
                return Const(-a.value) if isinstance(a, Const) else Neg(a)
            if e.type in ("int", "long") and (isinstance(a, (dict, _Signed))):
                # a signed integer: minus a natural number is no natural number unless it is zero
                return self.checked(_signed(*reversed(_parts(a))))
            self.fail("integers are natural numbers: no unary minus")
        if op == "binary":
            return self.binary(e)
        if op == "index":
            return self.realize(self.load(e)) if e.type == "float" else self.load(e)
        if op == "reduce":
            return self.realize(self.reduce(e))
        if op == "call":
            return self.realize(self.call(e))
        if op == "select":
            return self.select(e)
        self.fail(f"unsupported expression {op}")

    # -- floats that are folds -------------------------------------------------
    #
    # A float is an expression (`Expr`), except while it is the start of a maximum (-infinity)
    # or has passed through a shuffle: then it is a `warp.Fold` or `warp.Shfl`, which `max`, `+`,
    # a shuffle, an assignment, a declaration and a call of a function with it as an argument
    # carry along (`lanes`), and every other use turns into the expression it stands for
    # (`realize`, which refuses what it cannot: -infinity, and a value another lane held).

    def realize(self, x):
        if isinstance(x, warp.Reduced):
            return self.unreduce(x)
        if not warp.folded(x):
            return x
        return warp.realize(x, self.L.fresh, self.L.folds, self.fail)

    def lanes(self, e: Node):
        """The value of a float expression, which may be a fold, as `value` reads it otherwise."""
        op = e.op
        if op == "reduce":
            return self.reduce(e)
        if e.type != "float":
            return self.value(e)
        if op == "var":
            return self.read(e.value)
        if op == "unary" and e.value == "-" and e.kids[0].op == "inf":
            return warp.Fold("max", ())
        if op == "binary" and e.value == "*" and any(k.op == "inf" for k in e.kids):
            other = e.kids[1] if e.kids[0].op == "inf" else e.kids[0]
            why = "both factors are infinity" if other.op == "inf" else _not_minus_one(other)
            if why is not None:
                self.fail(f"infinity is read as -INF (-1 * INF), the starting value of a maximum: {why}")
            return warp.Fold("max", ())
        if op == "binary" and e.value == "+":
            x, y = (self.realize(v) if isinstance(v, warp.Reduced) else v
                    for v in (self.lanes(e.kids[0]), self.lanes(e.kids[1])))
            return warp.combine("sum", x, y, self.fail) if warp.folded(x) or warp.folded(y) else Add(x, y)
        if op == "call":
            return self.call(e)
        if op == "index":
            return self.load(e)
        if op in ("unary", "binary") and any(k.op == "inf" for k in e.kids):
            self.fail("infinity is read as -INF (-1 * INF), the starting value of a maximum")
        return self.value(e)

    def thread(self, what: str, axis: str):
        """`threadIdx`, `blockIdx`, `blockDim` or `gridDim` along one axis. A thread's place in its
        block is the linear id `x + X * (y + Y * z)` (CUDA's own: its warp is that id / 32), so
        `threadIdx.y` is `(id / X) % Y` and `threadIdx.z` is `id / (X * Y)`, and likewise for a
        block in its grid. An axis the launch line does not state is refused (`_states`)."""
        k = "xyz".index(axis)
        dims = self.bdims if what in ("threadIdx", "blockDim") else self.gdims
        if k >= len(dims):
            self.fail(f"{what}.{axis}: the launch line does not state that dimension")
        if what in ("blockDim", "gridDim"):
            return ipoly.const(dims[k])
        ident = self.env["%lane" if what == "threadIdx" else "%block"]
        total = math.prod(dims)
        below = math.prod(dims[:k])
        if dims[k] == 1:
            return {}
        if k == 0 and total == dims[0]:
            return ident                                            # the whole id: a one-dimensional launch
        digit = ident
        if below > 1:
            digit = ipoly.poly(IBin("//", ipoly.expr(digit), IConst(below)), self.hi)
        if below * dims[k] < total:
            digit = ipoly.poly(IBin("%", ipoly.expr(digit), IConst(dims[k])), self.hi)
        return digit

    def whole(self) -> IVar | None:
        """The position variable g, while the lane is still g % block and no thread has been set aside."""
        lane = self.env.get("%lane")
        if self.grid == 1 or self.block == 1 or not lane or len(lane) != 1:
            return None
        (m, c), = lane.items()
        atom = m[0] if len(m) == 1 and c == 1 else None
        if (isinstance(atom, IBin) and atom.op == "%" and isinstance(atom.a, IVar) and atom.b == IConst(self.block)
                and self.ranges.get(atom.a.name) == self.grid * self.block):
            return atom.a
        return None

    def rejoin(self, p: dict) -> dict:
        """(g / B) * B + g % B is g: the thread's position from its block and lane,
        like any number from its quotient and remainder."""
        return ipoly.recompose(p)

    def split(self):
        """Read the position as two variables: g = block * B + lane."""
        g = self.whole()
        if g is None or self.calls:
            self.fail("a condition on the thread compares one index with a constant")
        block, lane = self.variable(self.grid), self.variable(self.block)
        names = [a.name for p in (block, lane) for m in p for a in m]
        self.domain = [d for d in self.domain if d != g.name] + names
        position = ipoly.expr(ipoly.add(ipoly.mul(block, ipoly.const(self.block)), lane))
        del self.ranges[g.name]
        self.substitute({g.name: position})

    def binary(self, e: Node):
        op = e.value
        a, b = e.kids
        if e.type == "bool":
            self.fail("a comparison is used as a condition")
        x, y = self.value(a), self.value(b)
        if e.type == "float":
            if op == "+":
                return Add(x, y)
            if op == "-":
                return Add(x, Neg(y))
            if op == "*":
                return Mul(x, y)
            if op == "/":
                return Fn("recip", y) if x == Const(1.0) else Mul(x, Fn("recip", y))
            self.fail(f"unsupported float operator {op}")
        if e.type.endswith("*"):
            pointer, offset = (y, x) if isinstance(x, dict) else (x, y)
            if op != "+" or not isinstance(pointer, (_Pointer, _Cells)) or not isinstance(offset, dict):
                self.fail("pointer arithmetic is pointer + offset")
            # in units of what it points at: an element of a buffer, or the cells of a struct
            pointee = e.type.removeprefix("const ")[:-1]
            scale = self.cells(pointee) if pointee.startswith("struct ") else 1
            return self.shifted(pointer, self.checked(ipoly.mul(offset, ipoly.const(scale))))
        if op == "&":
            return self.masked(x, y)
        if isinstance(x, _Signed) or isinstance(y, _Signed):
            return self.signed(op, x, y)
        if not isinstance(x, dict) or not isinstance(y, dict):
            self.fail(f"unsupported operands of {op}")
        if op == "+":
            return self.checked(self.rejoin(ipoly.add(x, y)))
        if op == "-":
            return self.difference(x, y, e.type)
        if op == "*":
            return self.checked(ipoly.mul(x, y))
        k = _constant(y)
        if op in ("/", "%", "<<", ">>") and (k is None or (k < 1 and op in ("/", "%")) or (k > 30 and op in ("<<", ">>"))):
            self.fail(f"the right side of {op} is a positive constant")
        if op == "<<":
            return self.checked(ipoly.mul(x, ipoly.const(2 ** k)))
        if op in ("/", ">>"):
            return ipoly.divide(x, k if op == "/" else 2 ** k, self.hi)[0]
        if op == "%":
            return ipoly.divide(x, k, self.hi)[1]
        self.fail(f"unsupported integer operator {op}")

    def address(self, e: Node) -> _Address:
        """The address of `p`, a pointer into a global buffer that the launcher passes: four bytes an
        element (the launcher stores float and int buffers only), from a base address that is a multiple
        of `ALIGNED`. Not __shared__ memory, the thread's own, or another rank's: nothing is known of those."""
        where = self.pointer(e)
        if self.L.mesh:
            self.fail("the address of a pointer is read on one GPU: the launcher for several does not check alignment")
        buf = self.L.buffers[where.buffer] if isinstance(where, _Pointer) else None
        if buf is None or where.rank is not None or buf.shared or self.L.elements.get(where.buffer) not in ("float", "int"):
            self.fail("the address of a pointer is read for a pointer into a float or int buffer of the kernel, not "
                      "__shared__ memory, the thread's own memory or another rank's")
        return _Address(where)

    def masked(self, x, y):
        """`x & m` for a constant m = 2^k - 1: the remainder of x by 2^k, for a natural number x, which an
        int or unsigned one is here. For an address, whose remainder by 2^k (k at most 4, `ALIGNED`) is the
        place's own: the buffer's base is a multiple of `ALIGNED` bytes, and the place is its offset times four
        bytes (`Plan.alignment`). A mask of anything else is not read."""
        if isinstance(y, _Address):
            x, y = y, x
        k = _constant(y) if isinstance(y, dict) else None
        if k is None or k < 0 or (k + 1) & k:
            self.fail("`&` is read with a constant that is a power of two less one: `x & 15`")
        if isinstance(x, _Address):
            if k + 1 > ALIGNED:
                self.fail(f"an address is masked with at most {ALIGNED - 1}: the launcher aligns buffers to "
                          f"{ALIGNED} bytes and promises nothing more")
            self.L.alignment = max(self.L.alignment, ALIGNED)
            return ipoly.divide(self.checked(ipoly.mul(x.where.offset, ipoly.const(4))), k + 1, self.hi)[1]
        if not isinstance(x, dict):
            self.fail("`&` is read for numbers that cannot be negative")
        return ipoly.divide(x, k + 1, self.hi)[1]

    def remainder(self, x: dict, y: dict):
        """`x - (x / w) * w` is `x % w`, for a constant w >= 1 and any natural x: the whole of
        what the subtraction takes away is the quotient times w, so it cannot go below zero."""
        for w in sorted({c for c in y.values()} | {a.b.value for m in y for a in m
                         if isinstance(a, IBin) and a.op == "//" and isinstance(a.b, IConst)}):
            if w >= 2:
                quotient, rest = ipoly.divide(x, w)
                if ipoly.mul(quotient, ipoly.const(w)) == y:
                    return rest
        return None

    def difference(self, x: dict, y: dict, ctype: str):
        """x - y for natural x and y: natural if it cannot be negative, `x % w` for `x - (x / w) * w`,
        and otherwise (an int, which may be negative) a `_Signed`."""
        try:
            return _sub(x, y, self.who)
        except Reject:
            rest = self.remainder(x, y)
            if rest is not None:
                return rest
            if ctype not in ("int", "long"):
                raise
            return self.checked(_signed(x, y))

    def signed(self, op: str, x, y):
        """+ - * on integers that may be negative (`_Signed`): pos - neg on each side."""
        (a, b), (c, d) = _parts(x), _parts(y)
        if op == "+":
            return self.checked(_signed(ipoly.add(a, c), ipoly.add(b, d)))
        if op == "-":
            return self.checked(_signed(ipoly.add(a, d), ipoly.add(b, c)))
        if op == "*":
            return self.checked(_signed(ipoly.add(ipoly.mul(a, c), ipoly.mul(b, d)),
                                        ipoly.add(ipoly.mul(a, d), ipoly.mul(b, c))))
        self.fail(f"a subtraction may go below zero, and the integer that does is not an operand of {op}")

    def load(self, e: Node):
        if e.type.startswith("struct "):
            return self.fetch(self.place(e), e.type)
        base, index = self.value(e.kids[0]), self.value(e.kids[1])
        if isinstance(base, _Cells):        # a float of a thread's own struct, reached through a pointer
            return self.fetch(self.shifted(base, index), e.type)
        if isinstance(base, _Table):
            # entry v of a table of peer pointers: the buffer on the rank v along its axis
            n = self.L.mesh[base.axis][1]
            if not isinstance(index, dict) or self.upper(index) >= n:
                self.fail(f"a table of peer pointers is read at a position that may reach {self.upper(index)}, "
                          f"past its {n} ranks")
            coords = tuple(ipoly.expr(index) if k == base.axis else IVar(u)
                           for k, u in enumerate(self.L.rank_vars.values()))
            return _Pointer(base.buffer, {}, True, coords)
        if isinstance(base, _Array):
            self.access(base, writing=False)
            self.touch(base, writing=False)
            if self.upper(index) >= len(base):
                self.fail(f"a thread's own array of {len(base)} elements is read at a position that may reach "
                          f"{self.upper(index)}")
            k = _constant(index)
            if k is None and base.each is None:
                if self.summing or any(f.kind == "each" for f in self.frames):
                    raise _Unroll(f"{self.who}: a thread's own array is read at a position that changes in a loop")
                self.fail("a thread's own array is read at a constant position inside it, or at any position once "
                          "a loop has written every element at its counter")
            return self.at(base, index)
        if not isinstance(base, _Pointer):
            self.fail("unsupported subscript")
        return self.load_at(base, index)

    def load_at(self, base: _Pointer, index: dict):
        """What the buffer holds at `base[index]`, a load that is checked and recorded."""
        flat = self.position(base, index, "reading")
        buf = self.L.buffers[base.buffer]
        where = buf.name.split("@")[0]
        lo, hi = flat.get((), 0), self.upper(flat)
        if buf.written == self.launch and self.grid > 1 and not buf.shared:
            self.fail(f"{where} is read in the launch that writes it, and blocks do not wait for each other")
        if buf.written == self.launch and buf.name in self.L.updates:
            self.fail(f"the launch that stores a row of {where} reads nothing from it")
        if base.rank is not None:
            if buf.written == self.launch:
                self.fail(f"{where} is read on another rank by the launch that writes it")
            self.peer_reads.add(buf.name)
        region = next((r for r in buf.regions if r.lo <= lo and hi < r.hi), None)
        if region is None:
            limit = buf.size if buf.size is not None else max((r.hi for r in buf.regions), default=0)
            if hi >= limit:
                self.fail(f"reading {where}: index may reach {hi}, past the end of a buffer of {limit}")
            self.fail(f"reading {where}[{lo}..{hi}]: not one tensor written before the last barrier")
        if (buf.name in self.L.updates and not buf.shared and base.rank is None and self.warps is None
                and not any(s.buffer == buf.name for s in self.stores)):
            # An input that an update line says is overwritten, read before any store of the phase
            # has been made to it: the phase's stores decide whether this is the thread's own
            # element (`owned`). Until then it is held back; where it is not, it is an ordinary load.
            # A kernel read lane by lane (`_Warps.in_place`) has its own check, over `touched`.
            self.reads.append(_Read(buf.name, flat, tuple((v, self.ranges[v]) for v in self.domain), lo, hi + 1))
        else:
            self.loads.append((buf.name, lo, hi + 1))
        self.touched.append(("load", buf.name, frozenset(flat.items())))
        rel = _sub(flat, ipoly.const(region.lo), self.who)
        try:
            axes = cuda._split(ipoly.expr(rel), region.shape, self.hi)
        except Reject as r:
            raise Reject(f"{self.who}: reading {where}: {r}") from None
        if region.view is not None:
            # a split input: the rank's block of it
            a, u, b = region.view
            axes = axes[:a] + (IBin("+", IBin("*", IVar(u), IConst(b)), axes[a]),) + axes[a + 1:]
        elif region.launch >= 0 and self.L.mesh:
            # memory a launch wrote: this rank's, or through a peer pointer another rank's
            axes = (base.rank if base.rank is not None else tuple(IVar(u) for u in self.L.rank_vars.values())) + axes
        if buf.kind == "index":
            return {(IRead(region.name, axes),): 1}
        return Read(region.name, axes)

    def call(self, e: Node, statement: bool = False):
        marker, *args = e.kids
        name = e.value
        if marker.op == "user":
            return self.inline(name, args, statement, marker.value == "maybe", id(e))
        if statement:
            self.fail(f"the value of {name}(...) is not used")
        if name == "__ldg":
            # `__ldg(p)` is `*p`, loaded in a way that is right only for memory no thread of
            # the launch writes: the GPU may answer from a cache that a store does not reach.
            where = self.pointer(args[0])
            if not isinstance(where, _Pointer) or self.L.buffers[where.buffer].shared:
                self.fail("__ldg reads a buffer, not __shared__ memory or a thread's own")
            buf = self.L.buffers[where.buffer]
            if buf.written == self.launch:
                self.fail(f"{buf.name} is read with __ldg and written by the same launch: __ldg reads memory "
                          "that no thread of the launch writes")
            self.ldg.add(buf.name)
            return self.fetch(self.aligned(where, e.type), e.type)
        if name == "__shfl_xor_sync":
            return self.shuffle(e)
        if name == "fmaxf":
            # max is where -infinity ends up and where lanes' values meet: its operands may be folds
            x, y = (self.realize(v) if isinstance(v, warp.Reduced) else v for v in (self.lanes(a) for a in args))
            if warp.folded(x) or warp.folded(y):
                return warp.combine("max", x, y, self.fail)
            xs = [x, y]
        else:
            xs = [self.value(a) for a in args]
        if name in ("expf", "logf", "sqrtf"):
            return Fn(name[:-1], xs[0])
        if name == "rsqrtf":
            return Fn("recip", Fn("sqrt", xs[0]))       # the real 1 / sqrt(x), as `1.0f / sqrtf(x)` reads
        if name in ("imin", "imax"):
            return self.integer_extremum(name == "imax", *xs)
        if name == "fmaxf":
            a, b = xs
            if b == Const(0.0):
                return Fn("relu", a)
            if a == Const(0.0):
                return Fn("relu", b)
            return Add(b, Fn("relu", Add(a, Neg(b))))        # max(a, b) = b + relu(a - b)
        if name == "fminf":
            a, b = xs
            return Add(a, Neg(Fn("relu", Add(a, Neg(b)))))    # min(a, b) = a - relu(a - b)
        if name == "fabsf":
            return Add(Fn("relu", xs[0]), Fn("relu", Neg(xs[0])))
        if name == "fmaf":
            return Add(Mul(xs[0], xs[1]), xs[2])
        self.fail(f"unsupported call {name}(...)")

    def reduce(self, e: Node):
        """`BlockReduce<float, N>(storage).Reduce(v, plus, n)` of CUB (CCCL 3.x), as a launch of `block` threads with
        n = block calls it: the sum of v over the block's lanes, in thread 0 (`warp.Reduced`).

        What it is, from the library's source and the PTX NVRTC makes of it (docs in NOTES.md of vllm-rmsnorm):
        for n of N or more it is `Reduce<true>`, the same warp folds with every lane valid; for n below N it is
        `Reduce<false>`: each warp's lanes up to its last valid one are folded by
        `shfl.sync.down` with the clamp at the last valid lane, so that lane 0 of a warp holds the sum of its valid
        lanes and no lane is read beyond them; the lane 0s write their warp's sum to the storage, the block waits
        (`__syncthreads`) and thread 0 adds the sums of the warps that hold a valid thread. The result is the sum
        of v over the n lanes, which the reals add in any order, and is defined in thread 0 only.

        Assumed of the library: those algorithms and no other (the default WARP_REDUCTIONS, one dimension, no
        legacy arch: the reader refuses other class arguments, `Plan.assumes` the CUB_VERSION that was read); N a
        multiple of 32 in [32, 1024] and the block no larger than N; n equal to the block, so that every thread
        that exists is valid and none that does not is read; every thread of the block reaches it, outside any loop
        or branch (it holds a barrier); the storage is used by this one call; and the lanes of the last warp that
        a block smaller than 32 threads does not have take no part in the `shfl.sync` of the full mask, as for
        threads that have exited (what CUB relies on for every block that is not a multiple of 32)."""
        storage, value, count = e.kids
        held = self.env.get(storage.value)
        n = e.value[0]
        if not isinstance(held, _Storage) or held.n != n or held.used:
            self.fail("a block reduction uses the storage declared for it, once")
        if self.nested or self.calls or self.lane is not None or not self.uniform or self.whole() is not None:
            self.fail("a block reduction is reached by every thread of the block, outside loops, branches and calls: "
                      "it holds a barrier")
        if math.prod(self.bdims[1:]) != 1:
            self.fail("a block reduction is read for a launch whose block is one-dimensional: the class takes "
                      "BLOCK_DIM_Y = BLOCK_DIM_Z = 1")
        if n % 32 or not 32 <= n <= 1024 or self.block > n:
            self.fail(f"a block reduction of {n} threads is a multiple of 32 up to 1024, and the block no larger")
        valid = _constant(self.value(count)) if isinstance(self.value(count), dict) else None
        if valid != self.block:
            given = valid if valid is not None else "a variable number of"
            self.fail(f"a block reduction of {self.block} threads is given {given} valid threads: every thread that "
                      "exists takes part, and none that does not")
        held.used = True
        self.L.reduced = True
        x = self.value(value)
        lane = self.env["%lane"]
        if not lane:                                       # one thread: the sum of one
            return warp.Reduced(x)
        (atom, c), = lane.items() if len(lane) == 1 else ((None, None),)
        if c != 1 or atom is None or len(atom) != 1 or not isinstance(atom[0], IVar) or self.ranges.get(atom[0].name) != self.block:
            self.fail("a block reduction is read where the thread's lane is a variable of its own")
        t = self.L.fresh()
        self.ranges[t] = self.block                        # (a quotient of the sum's own variable needs its bound)
        return warp.Reduced(core.Sum(t, self.block, self.tidy(core.subst(x, {atom[0].name: IVar(t)}))))

    def unreduce(self, x: warp.Reduced):
        """A block reduction's result where the thread is the first of its block: the sum itself."""
        if self.env["%lane"] != {} and _constant(self.env["%lane"]) != 0:
            self.fail("the result of a block reduction is read by the first thread of the block only (the library "
                      "leaves it undefined in the others)")
        return x.expr

    def integer_extremum(self, largest: bool, x, y):
        """`max(x, y)` or `min(x, y)` of two ints: the one that is the extremum whatever the thread, or
        refused. Natural numbers only; where which is the larger depends on the thread no number stands
        for it."""
        if not isinstance(x, dict) or not isinstance(y, dict):
            self.fail("max and min of ints are read for integers that cannot be negative")
        for a, b in ((x, y), (y, x)):
            # a is at least b for every thread: a's smallest value is not below b's largest
            if a.get((), 0) >= self.upper(b):
                return a if largest else b
            if self.upper(a) <= b.get((), 0):
                return b if largest else a
        self.fail("max or min of two ints, where which is larger depends on the thread")

    def shuffle(self, e: Node):
        """`__shfl_xor_sync(0xffffffff, v, k)`: the value v of lane l ^ k, for k a constant below
        32. The 32 lanes of a warp are run side by side, and this is where they meet
        (`warp.Lockstep`): every lane must arrive at this shuffle of the text, reached through the
        same calls from the same call sites of the text, in the same iteration of every loop
        around it, with the same warps still running and the same k (`warp.Meeting`)."""
        if self.lane is None:
            self.fail("a warp shuffle is read in a kernel whose block is whole warps, one lane at a time")
        if not self.mask(e.kids[3]):
            self.fail("__shfl_xor_sync is read with the mask 0xffffffff, every lane of the warp")
        if _constant(self.value(e.kids[4])) != warp.LANES:
            self.fail("__shfl_xor_sync is read with the width 32, the whole warp")
        value = self.lanes(e.kids[1])
        k = _constant(self.value(e.kids[2]))
        if k is None or not 0 <= k < warp.LANES:
            self.fail("the lane mask of a shuffle is a constant below 32")
        if self.summing or self.carrying is not None or self.phased is not None:
            self.fail("a shuffle is not read inside a loop that is read as a sum or a recurrence")
        if self.divergent:
            self.fail("a shuffle is executed by every lane of the warp, and an arm of ?: on a float comparison or on "
                      "a loaded index is executed by the lanes whose values compare that way")
        # the same shuffle of the text, reached through the same calls from the same call sites of the text, in the
        # same iteration of every loop around it: the lanes meet at one instruction of the compiled code, not at two
        # that the compiler could tell apart (`if (lane < 16) v = step(v, 1); else v = step(v, 1);` is two call
        # sites of one function, two shfl.sync instructions, which sm_6x does not pair)
        n = self.warps.number
        key = warp.Meeting(n("shuffle", id(e)), tuple((c.name, c.serial, n("call site", c.site)) for c in self.active),
                           tuple((n("loop", b), it) for b, it in self.iterating),
                           tuple((v, self.ranges[v]) for v in self.domain))
        return self.warps.lockstep.exchange(self.lane, key, k, value)

    def inline(self, name: str, args, statement: bool, maybe: bool = False, site: int = 0):
        """Run a `__device__` function in place of its call. `statement`: the call is a
        statement of its own. `maybe`: C++ may evaluate it another number of times than once
        (`effect`)."""
        fn = self.L.unit.functions[name]
        *params, body = fn.kids
        if self.calls >= 32:
            self.fail("calls are nested too deeply")
        if statement and self.calls == 0 and self.whole() is not None and self._lane_loop(name, set()):
            # The function (or one it calls) has a loop that strides from the lane, which is read
            # in the position split into block and lane (`loop`). The split is a change of
            # variables for the whole thread, and inside a call it could not reach what the
            # caller holds; so it is made here, before the call: a statement of its own, which no
            # other value of the expression waits on.
            self.split()
        born = len(self.arrays)             # what the thread declares from here on is the call's own
        values = [self.argument(p, a) for p, a in zip(params, args, strict=True)]
        if fn.value[2]:
            self._restrict_arguments(name, params, values, fn.value[2])
        outer_env, outer_who = self.env, self.who
        self.env = {p.value: v for p, v in zip(params, values, strict=True)}
        self.env["%lane"], self.env["%block"] = outer_env["%lane"], outer_env["%block"]
        if _PLACE in outer_env:             # a store made by the function, in a loop that carries floats
            self.env[_PLACE] = outer_env[_PLACE]
        self.frames.append(_Frame("top", {p.value for p in params}))
        self.calls += 1
        self.nested += 1
        self.serial += 1
        self.active.append(_Call(name, self.serial, born, statement, maybe, site, self.nested))
        result = None
        try:
            statements = list(body.kids)
            last = statements[-1] if statements else None
            if fn.type != "void":
                if last is None or last.op != "return" or len(last.kids) != 1:
                    self.fail(f"{name} returns its value in its last statement")
                statements.pop()
            declared = []
            for st in statements:
                if st.op == "return":
                    self.fail(f"{name} returns only in its last statement")
                self.stmt(st, declared)
                if self.active[-1].serial in self.finished:
                    break                   # it returned inside a branch that every thread takes
            if fn.type != "void":
                with self.full():
                    result = self.lanes(last.kids[0]) if fn.type == "float" else self.value(last.kids[0])
            elif not statement:
                self.fail(f"{name} has no value")
            where = result.array if isinstance(result, _Cells) else result
            if isinstance(where, _Array) and where.uid >= born:
                # Its parameters, its locals and the temporaries made for its arguments are
                # gone when it returns: C++ leaves a use of such a pointer undefined, and
                # NVRTC compiles one to anything (a kernel that stores nothing, for one).
                self.fail(f"{name} returns a pointer to a parameter or a local of its own, which does not "
                          "outlive the call")
        finally:
            self.active.pop()
            self.frames.pop()
            self.nested -= 1
            self.calls -= 1
            self.env, self.who = outer_env, outer_who
        return result

    def _restrict_arguments(self, name: str, params, values, restrict):
        """A function whose pointer parameters are `__restrict__` (the reader blanked the
        word, `clang.without_compiler_hints`) is read as a function without it, which is what
        it computes when the promise holds: through a restrict pointer p, an object that is
        modified is reached by no pointer that is not based on p. Where it does not hold, C++
        leaves the function undefined and NVRTC may move a load past a store. So the promise is
        checked at each call, on pointers into the buffers of the kernel (a pointer to the
        thread's own array, or a peer's, is refused): no buffer is reached by two pointer
        parameters when one of them is `__restrict__` and one is not `const`, which is the
        only kind that can write it (the reader takes no const away). Buffers that all the
        parameters reaching them only read may be reached by several."""
        reaching: dict[str, list] = {}
        for p, v in zip(params, values, strict=True):
            if not p.type.endswith("*"):
                continue
            if not (isinstance(v, _Pointer) and v.rank is None):
                self.fail(f"{name} has __restrict__ pointer parameters, which are checked only for pointers into "
                          f"the kernel's buffers: the argument for {p.value} is not one")
            reaching.setdefault(v.buffer, []).append(p)
        for buffer, ps in reaching.items():
            if len(ps) > 1 and any(p.value in restrict for p in ps) and any(not p.type.startswith("const ") for p in ps):
                self.fail(f"{name}: its pointer parameters {' and '.join(p.value for p in ps)} all reach {buffer}, "
                          "one of them __restrict__ and one that may write it: a restrict pointer may not share "
                          "what is written")

    def _lane_loop(self, name: str, seen: set) -> bool:
        """Whether a function, or one it calls, has a `for` loop whose counter starts at `threadIdx.x`."""
        if name in seen:
            return False
        seen.add(name)
        stack = [self.L.unit.functions[name].kids[-1]]
        while stack:
            n = stack.pop()
            if not isinstance(n, Node):
                continue
            if n.op == "for" and n.kids[0].op == "decl" and n.kids[0].kids:
                start = n.kids[0].kids[0]
                while start.op == "convert" and start.type in ("int", "uint", "long"):
                    start = start.kids[0]
                if start.op == "thread" and start.value == ("threadIdx", "x"):
                    return True
            if n.op == "call" and n.kids and n.kids[0].op in ("user", "maybe") and n.value in self.L.unit.functions \
                    and self._lane_loop(n.value, seen):
                return True
            stack.extend(n.kids)
        return False

    def argument(self, prm: Node, arg: Node):
        """What a parameter holds for an argument. A struct by value is a copy of its own. A
        reference is the struct the argument names: the function reads and writes that
        struct itself, so two references to one struct see each other's writes, as in C++.
        An argument that names no place (what another call returned) is held in a temporary
        that the const reference names."""
        ctype = prm.type
        if ctype.endswith("&"):
            if self._lvalue(arg):
                where = self.place(arg)
                if not isinstance(where, _Cells):
                    self.fail(f"parameter {prm.value}: a reference names a struct of the thread's own, not "
                              "a buffer's memory")
                self.inside(where, self.cells(ctype))
                return where
            return _Cells(self.own(list(self.record(arg, ctype)), ctype), 0)
        if ctype.startswith("struct ") and not ctype.endswith("*"):
            return self.own(list(self.record(arg, ctype)), ctype)
        if ctype == "uint" and arg.op == "int" and arg.value == 0xffffffff:
            return _MASK                # (only a shuffle reads it: `read`)
        if ctype == "uint" and arg.op == "var" and self.env.get(arg.value) is _MASK:
            return _MASK
        if prm.kids == ("const&",):
            self.constant_reference(prm, arg)
        return self.lanes(arg) if ctype == "float" else self.value(arg)

    def constant_reference(self, prm: Node, arg: Node):
        """A `const float&` parameter is read as a float, the value the argument has when the call
        begins. That is the float it names for as long as the call runs unless something the call
        runs writes the object it names, by another name. The names a float has are a float local
        (no pointer reaches one: the reader refuses `&` on a float), an element of a kernel's
        buffer (no launch writes a buffer it reads, except one overwritten in place, which is not
        passed this way), and an element of the thread's own array, which a `float*` the call
        was given may be. So an argument that is that last one is refused."""
        e = arg
        while e.op == "convert":
            e = e.kids[0]
        if e.op in ("member", "deref"):
            self.fail(f"parameter {prm.value}: a const float& is not passed a field of a struct")
        if e.op != "index":
            return                      # a local, or a value: a temporary that nothing else names
        base = self.pointer(e.kids[0])
        if not isinstance(base, _Pointer) or base.rank is not None or base.buffer in self.L.updates \
                or self.L.buffers[base.buffer].written == self.launch:
            self.fail(f"parameter {prm.value}: a const float& is passed an element of a kernel buffer that this "
                      "launch reads and does not write, or a value, not an element of the thread's own array")

    def select(self, e: Node):
        c, a, b = e.kids
        if e.type in ("int", "uint", "long"):
            # `(i >= n) ? 0 : m`: the integer of the arm that is taken, when every thread takes the same one (the
            # condition is decided for the thread: a constant, or a comparison the position settles); the other
            # arm is not read. An integer chosen differently by different threads is refused.
            verdict = self.decide(self.condition(c))
            if not isinstance(verdict, bool):
                self.fail("a conditional expression that chooses an integer is decided for every thread alike")
            return self.value(a if verdict else b)
        if e.type != "float":
            self.fail("a conditional expression chooses between two floats or two integers")
        cond = self.condition(c)
        if cond[0] == "float":
            _, op, p, q = cond
            if op not in ("<", "<=", ">", ">="):
                self.fail("a float condition is a comparison with < or >")
            if op in ("<", "<="):
                p, q = q, p                        # the test now reads p > q, or p >= q
            strict = op in ("<", ">")
            self.divergent += 1         # C++ runs one arm, for the lanes whose values compare that way: not a shuffle
            try:
                x, y = (self.lanes(a), self.lanes(b)) if self.lane is not None else (self.value(a), self.value(b))
            finally:
                self.divergent -= 1
            zero = Const(0.0)
            # a sum of values from other lanes is a number like any other here; a maximum of them stays a fold
            p, q, x, y = (self.realize(v) if isinstance(v, warp.Fold) and v.op == "sum" else v for v in (p, q, x, y))
            folded = any(warp.folded(v) for v in (p, q, x, y))
            if (x, y) == (p, q) and (folded or (self.lane is not None and zero not in (p, q))):
                # Read lane by lane, a maximum `a > b ? a : b` is a fold of its terms, as `fmaxf` is, so that the
                # lanes' maxima can meet in a shuffle: the terms are then the leaves of the reduction
                return warp.combine("max", p, q, self.fail)
            if folded:
                self.fail("a conditional expression on values from other lanes is a maximum, `a < b ? b : a`")
            # Where p equals q a maximum or a minimum has the same value on both
            # branches, so >= and > select the same function. A step does not.
            if (x, y) == (p, q):                   # p > q ? p : q
                return Fn("relu", p) if q == zero else Fn("relu", q) if p == zero else Add(q, Fn("relu", Add(p, Neg(q))))
            if (x, y) == (q, p):                   # p > q ? q : p
                return Add(p, Neg(Fn("relu", Add(p, Neg(q)))))
            if strict and q == zero and (x, y) == (Const(1.0), zero):
                return Fn("step", p)
            self.fail("a float condition selects a maximum, a minimum, relu or step")
        if cond[0] == "int" and cond[1] == "==":
            verdict = None
            try:
                verdict = self.decide(cond)
            except Reject:
                pass
            if not isinstance(verdict, bool):
                i, j = ipoly.expr(cond[2]), ipoly.expr(cond[3])
                self.divergent += 1     # a test that is not decided here may be on loaded indices: one arm per lane
                try:
                    x, y = self.value(a), self.value(b)
                finally:
                    self.divergent -= 1
                return Select(i, j, x, y)
        verdict = self.decide(cond)
        if isinstance(verdict, bool):
            return self.value(a if verdict else b)
        self.fail("a conditional expression on indices tests equality")


def _positive(e) -> bool:
    """Whether the expression is a positive real number whatever its inputs hold, by its shape: a positive
    constant, an exponential, the reciprocal of a positive number, a sum or a product of positive numbers, a
    reduction of at least one positive term from a positive start (`Sum` from zero too), a selection between two."""
    if isinstance(e, Const):
        return e.value > 0
    if isinstance(e, Fn):
        return e.name == "exp" or (e.name == "recip" and _positive(e.a))
    if isinstance(e, (Add, Mul)):
        return _positive(e.a) and _positive(e.b)
    if isinstance(e, core.Select):
        return _positive(e.a) and _positive(e.b)
    if isinstance(e, (core.Sum, core.Max)):
        start = e.init == Const(0.0) if isinstance(e, core.Sum) else _positive(e.init)
        return isinstance(e.size, int) and e.size >= 1 and _positive(e.body) and (start or _positive(e.init))
    return False


def _rank_expr(text: str, names: dict, who: str):
    """A rank's coordinate as a peer line writes it: digits, mesh axis names (this rank's
    coordinates), `+ * / %` and parentheses, with no spaces."""
    tokens = re.findall(r"\d+|[A-Za-z_]\w*|[+*/%()]", text)
    if "".join(tokens) != text:
        raise Reject(f"{who}: `{text}` is not a rank")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom():
        t = take() if peek() is not None else None
        if t == "(":
            v = total()
            if peek() != ")":
                raise Reject(f"{who}: `{text}` has an unclosed parenthesis")
            take()
            return v
        if t is not None and t.isdigit():
            return IConst(int(t))
        if t in names:
            return IVar(names[t])
        raise Reject(f"{who}: `{t}` in `{text}` is not a number or a mesh axis of the ranks line")

    def product():
        v = atom()
        while peek() in ("*", "/", "%"):
            op, w = take(), atom()
            if op != "*" and not (isinstance(w, IConst) and w.value > 0):
                raise Reject(f"{who}: `{text}` divides by what is not a positive number")
            v = IBin({"*": "*", "/": "//", "%": "%"}[op], v, w)
        return v

    def total():
        v = product()
        while peek() == "+":
            take()
            v = IBin("+", v, product())
        return v

    value = total()
    if pos != len(tokens):
        raise Reject(f"{who}: `{text}` is not a rank")
    return value


def evaluate(e, values: dict) -> int:
    """The number an index expression of constants and rank variables is."""
    if isinstance(e, IConst):
        return e.value
    if isinstance(e, IVar):
        return values[e.name]
    a, b = evaluate(e.a, values), evaluate(e.b, values)
    if e.op == "+":
        return a + b
    if e.op == "*":
        return a * b
    return a // b if e.op == "//" else a % b


def lift(src: str, spec: Program, unroll: bool = False) -> tuple[Program, Plan]:
    """Lift CUDA with launch lines into a program with the spec's inputs and outputs. With
    `unroll`, a loop of at most SHORT iterations that only accumulates is read one iteration
    after another, as it runs, instead of as a sum over its counter: the same program for the
    GPU, spelled as the terms added one by one."""
    return _Lift(clang.parse(src), spec, unroll).run()


def has_launches(src: str) -> bool:
    """Whether the text states a launch, so that it is read by this reader and not by the older one-thread-
    per-element format. A line that says `launch` and is not a launch line is one too: the reader then says
    what is wrong with it (`clang.parse`) instead of the older reader refusing the text for no reason it names."""
    return bool(clang._LAUNCH_ANY.search(src))
