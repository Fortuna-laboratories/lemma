# Several GPUs, step 2: a flag inside the kernel (design)

Step 1 ([MULTI_GPU_REPORT.md](MULTI_GPU_REPORT.md)) proves kernels whose GPUs synchronize
only on the host, between launches. Step 2 proves a fused one-shot all-reduce on 2 ranks in
one launch: each thread stores its partial, raises a flag, waits for the peer's flag, and
then adds the peer's partial, read through a peer pointer. This answers the report's open
questions 1 to 3 for one shape of kernel: one flag per thread, release/acquire at system
scope, and an epoch for reuse across calls. Phase 1 built the VC machinery
(`lemma/ptx/waits.py`, flag events in `symbolic._Mem`, `vc._check_sync`) and the small
target with its negatives (`flag_cases.py`, `test_multi_gpu_flags.py`). Phase 2 proved the
Llama-8B shape (`up_proj`, then one fused launch), and made the epoch a tested proof over
two consecutive calls on one flag buffer (`vc.Held`, `// lemma: epoch e+1 for KERNEL`).
It also closed a hole a reviewer found, shared with step 1: an access through a pointer
to one rank's block is now checked to stay in that block. The results are at the end.

## The kernel and its directives

One flag per thread (per output element). Thread t of rank u0:

```
acc = sum_k ...                           // the partial, as in step 1's down_proj
part[t] = acc                             // st.global.f32 to its own rank's block
release(flag + t, v)                      // st.release.sys.global.u32
while (acquire(flag_peer + t) != v) {}    // ld.acquire.sys.global.u32, spin
y[t] = acc + peer[t]                      // ld.global.f32 through the peer pointer
```

Each thread waits only for the same thread of the other rank. No CTA barrier is involved,
so the proof needs no cumulativity through `bar.sync`. CUDA writes the flag accesses as
inline asm, as vLLM's custom all-reduce does:

```
__device__ void st_release(unsigned* f, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(f), "r"(v) : "memory"); }
__device__ unsigned ld_acquire(const unsigned* f) {
  unsigned r; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(f) : "memory");
  return r; }
```

The writer may instead use a fence: `fence.acq_rel.sys;` (or `fence.sc.sys;`) and then
`st.relaxed.sys.global.u32`.

Directives, with step 1's lines unchanged:

```
// lemma: ranks 2
// lemma: sharded part
// lemma: sharded y
// lemma: peer peer part rank (u0+1)%2
// lemma: flag flag 16384 init 0               new: a flag buffer
// lemma: peer flag_peer flag rank (u0+1)%2    a peer line on a flag buffer
// lemma: launch fused grid 64 block 256
// lemma: epoch e+1 for fused2                 new: the host passes e + 1 to fused2 (two calls)
```

`// lemma: flag NAME SIZE init N [epoch PARAM]` declares a flag buffer. It holds SIZE
32-bit unsigned flags on each rank, split by rank like a sharded buffer, but it is not a
spec tensor and proves nothing by itself. `init N` says every flag is N when the module is
called. Without `epoch`, the host resets the flags to N before every call. With
`epoch PARAM`, the host sets them to N once, and passes the by-value `unsigned` parameter
PARAM, above N on the first call and larger on each later call (see "The epoch"). A peer
line may name a flag buffer as it names a sharded buffer. A flag buffer may be passed to
several launches of the module. The VC then carries what every flag holds from one launch
to the next (see "The epoch"). `// lemma: epoch PARAM+C for KERNEL` (C ≥ 1) says the host
passes the epoch plus C as KERNEL's parameter PARAM. It is how one call of the module runs
the fused kernel twice on one flag buffer.

The spec is step 1's sharded program. The fused launch writes both `part` and `y`:

```
def part[u0:2, i:4, n:4096] = sum[k:7168](h[u0, i, k] * w2[u0 * 7168 + k, n])
def y[u0:2, i:4, n:4096]    = sum[v:2](part[v, i, n])
```

Targets: a small shape (2 ranks, M=2, F=64 (32 per rank), N=64, one CTA of 128 threads per
rank), and the Llama-8B shape of step 1's Target 2 (4096 → 14336 → 4096, M=4, F/2 = 7168
per rank), where an `up_proj` launch precedes the fused launch. The fused launch replaces
`down_proj` and `allreduce_add`.

## What NVRTC emits (13.5, compute_90)

Checked on the CPU, no GPU:

* `st.release.sys.global.u32 [%rd11], %r5;` stays one instruction. The fence form is
  `fence.acq_rel.sys;`, then `mov.u32 %r5, 1;`, then `st.relaxed.sys.global.u32`.
* Both `do { r = acquire(f); } while (r != 1);` and `while (acquire(f) != 1) {}` compile to
  one block that loops on itself: `ld.acquire.sys.global.u32 %r6, [%rd2];`,
  `setp.ne.s32 %p2, %r6, 1;`, `@%p2 bra` back to the block. NVRTC does not copy the asm
  load in front of the loop. A loop written with a first load before it
  (`r = acquire(f); while (r != 1) r = acquire(f);`) keeps that load: the block before the
  loop ends with `ld.acquire`, `setp.eq`, and a jump past the loop.
* With an epoch, the comparison takes the parameter's register: `setp.ne.s32 %p2, %r7, %r2`.
* `while (acquire(f) < 1u)` compiles to `setp.eq.s32 %p2, %r6, 0`, so the loop exits on
  `r != 0`, not on `r == 1`.
* The flag pointers go to the asm as generic addresses, with no `cvta.to.global`. The VC
  already reads `cvta.to.global` as the identity.
* `__threadfence_system()` is `membar.sys`, `__threadfence()` is `membar.gl`, and a
  `volatile` flag is `st.volatile.global.u32` / `ld.volatile.global.u32`.
* A plain (non-volatile) `while (flag_peer[j] != 1) {}` loads the flag once, before the
  loop. The loop becomes `bra.uni` to itself, with no load inside.
* With `const float* __restrict__ peer`, the peer load is `ld.global.nc.f32`, which reads
  through the non-coherent cache.
* Before this step the gate refused every flag instruction when it lowered it: `memory
  operands st.release.sys...`, `unsupported instruction fence.acq_rel.sys`, and likewise
  for `membar.sys` and `.volatile`. The PTX reader parses them all. Now they lower to their
  own micro-ops (`SYNC_LOAD`, `SYNC_STORE`, `FENCE`, every scope, so that the VC can name
  a scope in a refusal), and the single-GPU gate still refuses them when it lowers
  (`run_parity.lower`: `a flag access or fence, outside a module with // lemma: flag
  lines`). Only `multi_gpu` lowers them, in a module with flag lines, and only the symbolic
  memory of a launch with flag buffers reads them: every other executor refuses them.

## The memory-model subset the VC states

These are the PTX ISA memory consistency model's terms. Every flag access has scope
`.sys`, the scope that holds the threads of every GPU and the host. `.cta` and `.gpu` do
not hold the peer GPU, so they are refused.

**Release pattern on a flag location F.** Either `st.release.sys.global.u32 [F]`, or a
`fence.sc.sys` or `fence.acq_rel.sys` followed by `st.relaxed.sys.global.u32 [F]`, with
only non-memory instructions between them (moves and address arithmetic). Then "before
the release" means "before the fence" as well. `membar.sys` is `fence.sc.sys` on sm_70
and later. `st.volatile` has the synchronization semantics of `st.relaxed.sys`. So
`__threadfence_system()` followed by a volatile store is also a release pattern. We may
admit it, but it is not needed for the targets.

**Acquire pattern.** `ld.acquire.sys.global.u32` only. (`ld.relaxed.sys` or
`ld.volatile` followed by a fence is also an acquire in the model. It is not admitted in
this step.)

**Synchronizes-with.** A release pattern synchronizes with an acquire pattern when the
acquire's load reads the value the release's store wrote. Both are morally strong: strong
operations at `.sys` scope, on the same 4-byte location.

**Happens-before.** Base causality order holds program order and synchronizes-with, so
the following chain is ordered: a store program-ordered before the release in thread W,
then the release, then (synchronizes-with) the acquire in thread R, then a load
program-ordered after the acquire in R. So W's earlier store happens before R's later
load.

**Reads-from.** Let the location of `part` that R loads have exactly one store in the
launch, W's weak `st.global` before the release. Every write before the launch (its
initial value) precedes W's store in causality order, because the host orders it before
the launch. The causality axiom then says R's load reads W's store or a store after it
in coherence order. No such later store exists, so R reads W's store. The two weak
accesses are ordered by causality order, so they do not race and the value is defined.

## Why reading v means reading the peer's release

The acquire reads location L = `flag_peer + t` and the loop exits only once it reads v.
The VC checks three things:

1. **One store per flag.** Every store to a flag buffer is a release pattern. Over the
   threads of all ranks, each flag element is stored exactly once (the check that output
   elements get today, so every element of the flag buffer is released).
2. **v is fresh.** No flag holds v when the launch starts. Without an epoch, v is a
   constant, and it differs from `init` (at the module's first launch on the buffer) or
   from every value the last launch on the buffer released. With an epoch, v is exactly
   the epoch the host passes this launch (see below). The VC checks this of every release,
   whether a wait observes it or not.
3. **No other writer.** Nothing outside the launch writes the flags or `part` during it
   (trusted, host).

So the only write of v to L is the one release, and the acquire that read v read from it.

## Which thread wrote it: matching by normal form

Every address is a polynomial over u0, the thread coordinates and the buffer bases, in
`ints`' normal form, as the VC computes it today. Let the acquire read flag element
A(u0, c), where c are the thread coordinates. Let a release of the launch store flag
element G(u0, c). Let σ be the substitution u0 := ρ(u0), with ρ one of the rank
expressions of the module's peer lines, or u0 itself. The VC requires:

* **The flag.** G[σ] ≡ A in normal form. Then the thread W = (ρ(u0), c), on the peer rank
  with the same coordinates, stores exactly the flag R waits for. Equality is checked,
  never assumed, so the choice of ρ cannot make a proof wrong.
* **W makes that release.** The threads that take the release's path are the threads that
  take the wait's path, and those conditions do not mention u0. (In both targets, every
  thread takes them.) By check 1, W's store is the only store to that flag. The VC checks
  that the two paths' conditions (with the conditions that reached them past a loop) are
  equal and mention only thread coordinates other than u0, and that the release stores
  the value the wait waits for.
* **The data.** On every path that makes the release, a store to `part` at element
  P(u0, c) comes before it (before the fence, in the fence form). The guarded load reads
  `part` at element Q(u0, c), and P[σ] ≡ Q. So the element R reads is the one W stored
  before its release. The exactly-once check of `part` makes W's store the only store to
  that element. That check also covers "no store to it after the release".
* **The order in R.** The guarded load is on the same path as the wait, after it. Both are
  in the same stretch between cutpoints, outside any counted loop. (A flag access, a fence
  or a wait in a counted loop's body is refused, `_Mem.no_sync`.)
* **The order in W.** W takes the wait's path too. On that path the release comes before
  the wait. Otherwise every thread would wait before it releases, and the kernel would
  deadlock. This does not prove the wait ends, but it refuses that kernel.

**Each pointer stays in its block.** Every pointer to a sharded or flag buffer points at
one rank's block, which is its own allocation on its own GPU. `vc.device_axis` gives each
such pointer its own base, `@buf~p`. `symbolic._Mem.blocks` turns an access through it into
the buffer's element rank · block + offset, and checks, per path, for every thread and
rank, that the offset stays inside the block. An access past the end of rank 0's block is
past the end of an allocation, not in rank 1's block, so it is refused. An address that
mixes two bases (`part + (flag_peer - flag)`) is refused too. Before phase 2 the VC read a
sharded buffer as one array, and a constant rank line let `p0[j + 128]` read rank 1's
block: a reviewer's kernel (`Blocks.test_load_past_the_end_of_a_peer_block`) proved with
Bend. Step 1 had the same hole (`test_multi_gpu.py`, `test_load_past_the_end_of_a_peer_block`).
The per-block check adds no trust: it only refuses more.

A load of a buffer the kernel also writes, that is not guarded this way, keeps today's
refusal, `part is read and written by the kernel`. Each failed match says what is missing.

Waiting on one's own flag needs no special case. Then σ is the identity and W = R, so W's
store is to `part[u0]`, not to the peer's block that R reads. The match fails.

## How an observed flag becomes step 1's "earlier launch"

In step 1, a later launch reads `part[(u0+1)%2, i, n]` because an earlier launch was
proved to store exactly `part`'s definition at every element, and the host ordered it
first. In step 2, the guarded load gets the same value: `part`'s definition (this launch's
stage spec) at the element read, through the VC's existing `_definition_at`. One-CTA
launches already read back an output after `bar.sync` this way (`_ReadBack`). The store
claim of `part`, proved by Bend for every u0 and every thread, says W's store is that
definition. The matching above says R's load returns W's store. So the flag plays the
part that the host's ordering of launches plays in step 1, and `bar.sync` plays in
`_ReadBack`. The `y` claim is then
`acc(u0) + part(ρ(u0), i, n) = sum[v:2](part[v, i, n])`, proved by Bend. Each claim is
proved without using itself.

Bend does not derive that form even at the small shape (the own partial is 32 unrolled
terms). So in a launch with flag buffers the own term is always cut at the `part` store
claim: `acc` is the very value stored there. Then the claim is
`part(u0) + part(ρ(u0)) = sum[v:2] part(v)` (each side `part`'s definition), step 1's
`allreduce_add` claim. The mechanism is `_cut_at_claims(every=True)`, which otherwise runs
only past the term budget; it is the same well-founded rewriting by derived claims. Bend
also needs the peer's block offset written rank first, `((u0 + 1) % 2) * 32 + k` as the
spec's `v * 32 + k`: `ints.to_iexpr` now writes a term whose atom mentions u0 as it writes
a bare `u0 * 32` (a printing order, step 1's trusted normal form).

## The spin-wait: a new kind of cutpoint, partial correctness only

A wait region is recognized on the control-flow graph, in one of two forms:

* **Loop only.** A block H that loops on itself: `ld.acquire.sys.global.u32 r, [a]`;
  `setp.ne r, v` (or `setp.eq` with `@!p`); `@p bra H`, and nothing else. Its only other
  predecessor falls or jumps into it, and H is not the entry. This is what NVRTC emits.
* **Load, then loop.** A block that ends with the same acquire, `setp.eq r0, v`, and a jump
  past the loop when they are equal, then a block H of the first form. Both loads read the
  same address and both compare with the same v.

`a` and `v` (an immediate or a register) are not written inside the region. Anything else
inside it refuses the wait (no trip count). That includes a second load, a store, a
barrier, an exit condition other than `r == v`, and `r != 0` or `r >= v`. A block that
loops on itself and loads with `.acquire`, `.relaxed` or `.volatile` but is not a wait
region (another load kind or scope, another exit, another shape) is a bad wait
(`waits.Bad`): the explorer refuses it when it reaches it, naming the buffer and what is
wrong. A wait region on a buffer that is not a flag buffer, or in a launch without flag
buffers, is refused too.

The region is not a counted loop. The explorer runs it as one step, the cutpoint's
summary:

* **Invariant.** Every register the region does not write keeps its value. The thread
  stores nothing and makes no barrier.
* **Exit.** The region is left only on an edge taken when the acquire just executed read
  v.
* **After.** The registers the region writes (r, the predicate) are unavailable. A
  later use of them is refused as "read before it is written".

This is partial correctness. Every claim is about the runs that leave the wait. A run
that spins forever proves nothing and claims nothing. Termination is trusted, and in
practice a run-time timeout catches deadlock. The wait head is removed from the cycle
heads (`_cycle_heads`) and from the proposer's loops (`natural_loops`), so a counted loop
before it (the K loop) is proposed and checked as today.

## The epoch

`// lemma: flag flag 16384 init 0 epoch e`. The proof is an induction over calls. Its
invariant: at the start of call k, every flag is below e_k.

* Call 1: every flag is 0 (init), and e_1 ≥ 1 (host).
* In the call: every flag store writes exactly the epoch the host passes that launch,
  e + C (C from an epoch line, else 0). The VC checks the stored value's polynomial
  against the epoch's variable. Every wait compares with the same value (check 3). So the
  value is fresh, and after the call every flag is at most e + top, where top is the
  largest C of the module. The VC states this bound as an integer check.
* Between calls the host passes e_{k+1} > e_k + top, with no wrap. So call k+1 starts with
  every flag below e_{k+1}.

Every other by-value scalar is a constant: `multi_gpu.bind` refuses any scalar that is not
a `// lemma: size`, and `verify` binds it with `dom.iconst`. The epoch is bound instead
the way a buffer base is: a variable e with a range, here [init + 1, 2^32 - 1 - top], held
in a register as e + C. A literal 1 fails check 2: when e can be 2, the flags may already
hold 1. A branch on e, or a float that depends on e, is refused as today, because a
condition may mention only thread and loop variables.

**What every flag holds (`vc.Held`).** `verify_launches` carries, for each flag buffer,
what every flag may hold when a launch starts:

* At the module's first launch on the buffer: below e (with an epoch), or exactly `init`
  (without one: the host resets the flags before every call).
* After a launch on the buffer: one of the values that launch released. Check 1 makes the
  launch release every flag exactly once. Nothing else writes the flags (trusted). The
  host lets every rank finish a launch before any rank starts the next (trusted, step 1).

Check 2 then asks, for each release of value v: if every flag is below e, that v - e ≥ 0
over the ranges; otherwise, that v - h is never 0 over the ranges, for each value h a flag
may hold. Both are interval bounds of `ints`, so they may refuse a valid kernel but never
accept a stale value.

**Two consecutive calls.** `flag_cases.two_calls_source` runs the fused kernel twice in one
call of the module, `fused` then `fused2`, on one flag buffer, each with its own `part`
and `y`. `// lemma: epoch e+1 for fused2` says the host passes e + 1 to the second. The VC
checks, and `TwoCalls.test_epoch_then_epoch_plus_one` asserts these checks by name:

* launch 1 releases e, and every flag is below e when it starts;
* launch 2 releases e + 1, and every flag holds e when it starts, left by launch 1:
  (e + 1) - e = 1 is never 0;
* when the module returns every flag is at most e + 1, so the next call needs e' > e + 1.

So the second call cannot consume a flag the first left: the only flags with value e + 1
are the second call's releases. Without the epoch line both launches release e, and launch
2 is refused (`a flag may already hold e when the launch starts, left by launch 1 of 2
(fused)`). Without an epoch, the literal 1 in both launches is refused the same way.
Literals 1 then 2 prove.

**Why one symbolic VC covers call 1 and call 2 of a module.** The VC holds for every e in
the range at once, under the invariant "every flag is below e". Call 1 meets it from
`init`. Call 2 meets it because call 1 left every flag at most e_1 + top (checked) and the
host passes e_2 > e_1 + top (trusted). So the same VC, with e := e_2, proves call 2. This
step between calls of the module is arithmetic on a checked bound and the trusted host
rule. It is the same freshness step that the two-launch module checks inside the VC, with
the host's e_2 > e_1 + top in place of the directive's e + 1. Binding e_1 = 1 and e_2 = 2
as constants would prove two calls only, so we do not do it.

The epoch proves that no call reads a flag left by an earlier call. It does not prove
that a rank which runs ahead into call k+1 does not overwrite its `part` while the peer
still reads it in call k (write-after-read). That ordering stays trusted host ordering,
as in step 1 (below). Real one-shot kernels discharge it with a second "end" flag, or by
switching buffers each call.

## Negatives (refused by the VC or by a Bend claim, never numerically)

| negative | refused by | message (planned) |
|---|---|---|
| flag raised before `part` is stored | VC, matching | `part is read and written by the kernel: no store of part at ((u0+1)%2)*... comes before the release its wait observes` |
| plain `st.global` to the flag (no release, no fence) | VC, store | `a store to flag buffer flag that is no release pattern (st.release.sys, or fence.sc.sys / fence.acq_rel.sys right before st.relaxed.sys)` |
| reader spins with `ld.volatile` | VC, wait | `the spin-wait at $L__BB0_2 reads flag with ld.volatile.global.u32, not ld.acquire.sys` |
| reader spins with a plain load (hoisted, the loop is `bra` to itself) | VC, load | `flag is a flag buffer: read only by the ld.acquire.sys of a spin-wait` |
| kernel waits on its own flag, reads the peer's `part` | VC, matching | `part is read and written by the kernel: the wait observes its own thread's release, which stores part at u0*...` |
| flag peer pointer and `part` peer pointer on different ranks | VC, matching | same: no ρ matches both |
| `part` read before the wait | VC, load | `part is read and written by the kernel` (as today) |
| peer read through `ld.global.nc` (`const __restrict__`) | VC, load | `part is written by the kernel and read through the non-coherent cache (ld.global.nc)` |
| fence or acquire at `.gpu` scope (`__threadfence()`, `membar.gl`) | VC | `scope .gpu does not hold the peer GPU` |
| kernel drops the peer's partial (`y = acc`) | Bend, `y` claim | `store_1: bend rejected` |
| kernel and sharded program both drop it | Bend, composition | `bend rejected the proof of eq_y` (step 1) |
| epoch declared, kernel stores a literal 1 | VC, epoch | `flag: the release stores 1, but every flag is only known to be below e (1 <= e < 2^32): an earlier call may have left it` |
| epoch declared, kernel waits for a literal 1 | VC, matching | `the release of thread (u0 := (u0 + 1) % 2) stores e, the wait reads until 1` |
| two calls on one flag buffer, literal 1 in both, no epoch | VC, launch 2 | `the release stores 1, but a flag may already hold 1 when the launch starts, left by launch 1 of 2 (fused)` |
| two calls on one flag buffer, epoch e in both (no epoch line) | VC, launch 2 | `the release stores e, but a flag may already hold e when the launch starts, left by launch 1 of 2 (fused)` |
| load past the end of a peer block (`rank 0` lines, `p0[j + 128]`) | VC, block | `part through fused_param_2 (rank 0's block, in bytes): element 512 + 4*tx may be outside [0, 512)` |
| peer block by pointer difference (`part + (flag_peer - flag)`) | VC, address | `... is not one buffer plus an offset (it mixes buffer bases)` |
| two releases of one flag element in one thread | VC, flag | `flag flag: two store sites write the same elements (offset 0); ...` |
| wait before the release | VC, matching | `the release of thread (u0 := (u0 + 1) % 2) is not before the wait on the path they both take` |

## Trusted, beyond step 1

* **The memory model.** The PTX ISA memory consistency model at `.sys` scope (release and
  acquire patterns, synchronizes-with, causality order, the coherence and causality
  axioms). Also: an aligned 4-byte strong access does not tear.
* **The hardware.** It implements that model for peer memory over NVLink. Over PCIe peer
  access, NVIDIA documents less (peer atomics are not always supported). We name NVLink
  only. PCIe stays trusted with that caveat, or is excluded.
* **ptxas** keeps the PTX memory model: it does not move a weak load above an acquire or a
  weak store below a release or fence. (The VC checks the PTX order NVRTC emits. A
  missing `"memory"` clobber that lets NVRTC hoist the peer load is refused, not trusted.)
* **Generic is global.** A generic address of global memory is its global address
  (`cvta.to.global` is the identity), as the flag asm uses it.
* **Termination of spin-waits.** Every rank launches the fused kernel, each thread raises
  its flag before it waits (the VC checks this order on the thread's path), and all CTAs of both ranks' grids are resident at once (64
  CTAs at the Llama shape). Otherwise a run may deadlock. A timeout catches that. It is
  never a wrong result.
* **Flag initial values.** The host sets them to `init`: before every call without an
  epoch, and once with one.
* **The epoch.** The host passes e above `init` on the first call. It passes e + C to the
  kernel of each `// lemma: epoch e+C for KERNEL` line, and e to every other kernel that
  takes the epoch. Every later call's e is above e + top of the call before, where top is
  the largest C (0 without epoch lines). It never wraps: e + top < 2^32. (Phase 1 trusted
  "a larger epoch on every call". The new part is the per-kernel e + C, and the step of
  more than top.)
* **One epoch on every rank.** In one call the host passes the same e to every rank's
  launch. The VC binds one epoch variable for both ranks.
* **No other writer.** During the launch, nothing but the launch writes the flag buffers
  or `part`.
* **Host ordering between calls.** As in step 1: every rank's launch of one call has
  finished before any rank's next launch writes the same buffers. Within the fused call,
  the ranks run at the same time (they wait for each other).
* **The new directives.** Which buffers are flags, their size and initial value, which
  parameter is the epoch, the C the host adds for a kernel (epoch lines), and the rank of
  each peer flag pointer.

## Open questions left

1. **N ranks.** Several waits per thread, one per peer, and an N-term rotated sum (step 1's
   question 4).
2. **Per-CTA flags.** One flag per CTA after `bar.sync` needs cumulativity: the barrier
   orders the CTA's stores before the one thread's release. Also writers at other
   coordinates, solved from the element as `_Scratch` solves a scratch writer.
3. **More acquire forms.** `ld.volatile` / `ld.relaxed.sys` followed by a fence. Exits on
   `r != init` (what NVRTC makes of `< 1u`) and on `r >= v`. Both are sound under the same
   freshness argument, but are not admitted yet.
4. **The end barrier.** Proving the write-after-read order across calls. The VC now
   carries the flags' values from launch to launch, but not who still reads a buffer.
5. **Liveness.** A proof that the wait ends (each peer's release is reached), with
   co-residency as a stated assumption.
6. **Other protocols.** NCCL's LL/LL128 pack the flag with the data in one 8- or 16-byte
   store and use no fence. They rely on single-copy atomicity of the wide store. Atomics
   (`red.release.sys`, counters) and two-shot reduce-scatter + all-gather.
7. **PCIe peers.** Whether to admit them, and what to cite.

## Results (NVRTC 13.5, `compute_90`, `LEMMA_STRICT=1`, CPU only)

Times are one test's wall time (NVRTC, VC and Bend) in the final run of
`test_multi_gpu_flags.py`: 45 tests, 714 s. Phase 1's are from its own runs.
`test_multi_gpu.py` (step 1, now 16 tests with the block regression): 308 s.

`multi_gpu.prove_module` now runs with the PTX gate's proof search in place
(`ptx_admit._patched`, `prover_patch`, untrusted: Bend checks what it finds). A
single-GPU check earlier in the process (`FailClosed.test_single_gpu_gate`) takes that
search out, and the Llama loop step was then rejected by Bend.
Claims per launch: a launch with a kept loop has its loop entry and step, then its stores.

| kernel module | launches (Bend claims per launch) | composition | time |
|---|---|---|---|
| small, `st.release.sys` writer (phase 1) | proved (2) | proved (y) | 65 s |
| small, `fence.acq_rel.sys` + `st.relaxed.sys` writer (phase 1) | proved (2) | proved (y) | 62 s |
| small, wait with a load before the loop (phase 1) | proved (2) | proved (y) | 58 s |
| small, K loop kept (`#pragma unroll 1`) (phase 1) | proved (4) | proved (y) | 9 s |
| small, `epoch e` (phase 1 by hand, phase 2 in `Targets.test_epoch`) | proved (2) | proved (y) | 59 s / 52 s |
| small, two calls on one flag: `fused` (e), then `fused2` (e + 1, epoch line) | proved (2, 2) | proved (y, y2) | 95 s |
| small, two calls on one flag without an epoch: 1, then 2 | proved (2, 2) | proved (y, y2) | 97 s |
| Target 1 shape, fused | not run (phase 2 ran the Llama shape) | — | — |
| Llama-8B: `up_proj` (h = relu(x W1ᵤᵀ)), then fused (part = hᵤ W2ᵤ, release, wait, y = acc + peer) | proved (3, 4) | proved (y) | 58 s |
| Llama-8B with `epoch e` | proved (3, 4) | proved (y) | 57 s |

The Llama fused launch's 4 claims are its K loop's entry and step, the `part` store and
the `y` store. Bend handles the shape, about as fast as step 1's `down_proj` and
`allreduce_add` (40 s for all of step 1's Target 2).

| negative | refused by | reason |
|---|---|---|
| flag raised before `part` is stored | VC | `part is read and written by the kernel: ... no store of part comes before the release ...` |
| plain `st.global` to the flag | VC | `a store to flag buffer flag that is no release pattern` |
| reader spins with `ld.volatile` | VC | `the spin-wait at $L__BB0_2 reads flag with ld.volatile.global.u32, not ld.acquire.sys` |
| reader spins with a plain load (hoisted) | VC | `flag is a flag buffer: read only by the ld.acquire.sys of a spin-wait` |
| waits on its own flag | VC | `... observes its own thread's release, which stores part at u0 * 128 + tx` |
| flag and data of different ranks (`flag_peer` at rank 1) | VC | `... observes the release of thread (u0 := 1)` |
| `part` read before the wait | VC | `part is read and written by the kernel` |
| peer read through `ld.global.nc` | VC | `part is written by the kernel and read through the non-coherent cache` |
| release, fence or acquire at `.gpu` scope | VC | `scope .gpu does not hold the peer GPU` |
| flag line with no ranks, sharded flag, bad init, two epochs | directives | `directives.Reject` (`Directives.test_refusals`) |
| kernel drops the peer's partial (`y = acc`) | Bend, `y` claim | `store_1: bend rejected` |
| epoch declared, kernel releases a literal 1 | VC | `flag: the release stores 1, but every flag is only known to be below e (1 <= e < 2^32): an earlier call may have left it` |
| epoch declared, kernel waits for a literal 1 | VC | `the release of thread (u0 := (u0 + 1) % 2) stores e, the wait reads until 1` |
| two calls, literal 1 in both, no epoch (reuse without a reset) | VC, launch 2 | `launch 2 of 2 (fused2): flag: the release stores 1, but a flag may already hold 1 when the launch starts, left by launch 1 of 2 (fused): a wait could observe that earlier release` |
| two calls, epoch e in both (no epoch line) | VC, launch 2 | `launch 2 of 2 (fused2): flag: the release stores e, but a flag may already hold e when the launch starts, left by launch 1 of 2 (fused)` |
| two calls, epoch declared, literals | VC, launch 1 | `flag: the release stores 1, but every flag is only known to be below e` |
| epoch line for a kernel no launch takes | binder | `epoch line for fused3, which no launch takes with epoch parameter e` |
| bad epoch lines (not an epoch, step 0, a kernel twice, wraps) | directives | `directives.Reject` (`Directives.test_epoch_steps`) |
| load past the end of a peer block (reviewer's kernel) | VC | `part through fused_param_2 (rank 0's block, in bytes): element 512 + 4*tx may be outside [0, 512)` |
| peer block by pointer difference | VC | `address ... is not one buffer plus an offset (it mixes buffer bases)` |
| two releases of one flag element | VC | `flag flag: two store sites write the same elements (offset 0); ...` |
| wait before the release (deadlock) | VC | `the release of thread (u0 := (u0 + 1) % 2) is not before the wait on the path they both take` |
| step 1: `peer[j] + peer[j + 16384]` with `rank 0` | VC | `part through allreduce_add_param_2 (rank 0's block, in bytes): element 65536 + ...` |

Before the per-block check, the reviewer's kernel proved with Bend, though on a GPU it
reads past the end of rank 0's allocation. The step 1 kernel has the same hole (its sum
is right if the two blocks were one array); it was not run on the old code.
