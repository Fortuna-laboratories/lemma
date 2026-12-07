# Compiled CUDA parity with Lemma's source readers

**Bend proved 28 of 146 corpus sources, with default math and with fast math alike** (it was 2 and 0 before multi-entry modules, thread guards, by-value sizes and dtype-blind float lowering). Every one of the 146 compiled modules now parses, and 144 lower completely in both modes. The proofs are 20 legacy saved CUDA tests (two of them two- and three-launch modules), both linear-readout proposals, the scalar dot product, and five dtype tests whose float conversions are read as the identity over the reals. Of the 19 shipped candidate/spec pairs, all 19 parse and lower, and 4 match their specs in a concrete CPU launch. None is proved yet: 8 stop at a shared-memory phase invariant, 6 at the typed memory contract for integer index buffers, 3 at intermediate buffers that are not spec tensors, and the two recurrences at a loop cutpoint invariant and a float comparison.

The shipped training step shows what moved. NVRTC emits four entries; the module now parses and lowers, and binding its launch plan stops because the buffer `partial` is neither a spec input nor a spec definition. The logits and attention pairs reach the verifier and stop at their first shared-memory load, which needs a phase invariant. The recurrences now bind their by-value `n`: `gated`, `cumsum_n` and `smooth_n` stop at the loop cutpoint invariant, `lif` at a float comparison, and the Astra cumulative sums at shared-memory invariants and integer operations (`div.s32`, `or.pred`, `not.b32`, signed immediates). The CPU replay of `tests/cuda/ed8adc930df8048a.cu` (six launches) differs from its reference because the reference itself is NaN where `sqrtf` meets a negative replay input, which CUDA's `fmaxf` then maps to 0. Three dtype tests prove over the reals and differ in the CPU replay by exactly their half or bfloat16 rounding.

The positive results are fixed-launch store proofs. Production admission still needs a candidate `Program` and launch plan for the complete module. [Source scorecard](#source-scorecard) · [Ranked blockers](#ranked-blockers) · [Retirement checklist](#checklist-for-retiring-the-cuda-readers)

## What changed in this round

- **Multi-entry modules.** `ptx.read_module` splits a module at brace depth zero, refuses anything but `.visible` between entries and duplicate names, and reads each entry with the module prelude (also scalar `.shared` variables). `ptx.read(text)` still requires exactly one entry; `ptx.read(text, name)` selects one. Parse and Lower pass only if every entry does. [Reader](ptx.py)
- **Launch sequences.** The harness binds the launches the source makes: `// lemma: launch` lines, or the legacy one-kernel-per-tensor order (256-thread blocks bounded by `if (i >= N) return;`). `vc.verify_launches` proves them in order: launch k is checked against a stage spec in which each buffer it writes is its spec definition, inlined (capture-free) down to spec inputs and the buffers earlier launches proved and wrote, which it reads as inputs. A buffer has one writing launch, nothing is read before it is written, and every output must be written. By composition the outputs hold the spec's values. The CPU replay runs the same sequence. [Launch proofs](vc.py) · [Harness](run_parity.py)
- **By-value sizes and thread guards.** A by-value integer parameter is this launch's number, as grid and block are: it must fit its PTX type, is read at its declared width and enters the integer domain with its certificate tree. Path conditions over the thread indices are evaluated exactly over the whole launch. A path no thread takes is dropped; a path some threads take must end at `ret`, has every access checked at exactly its threads, and is split into boxes whose union is exactly those threads, so the float claims and the exactly-once coverage range over the storing threads only. [VCs](vc.py)
- **Dtype-blind floats.** Lowering accepts the observed f16, bf16 and f64 arithmetic, float-to-float `cvt`, `.ftz` and `.approx` spellings, and unordered `setp`, keeping type and modifiers in the micro-op. Only the real-number domain reads them as the plain real operation (a constant bit pattern in an integer register is the finite float it encodes). Directed rounding, rounding to an integer, saturation, comparisons and base-2 exp/log still refuse there; the bit-exact word domain stays binary32-only, and the concrete runner rounds half and bfloat16 values to nearest even. [Lowerer](lower_ptx.py) · [Real domain](symbolic.py) · [Concrete domain](uop.py)
- **Spec decoding.** The restricted `spec.lm` decoder also reads `sum`, `max`, `select`/`delta`, division, unary minus, index arithmetic and 0-d reads, still requiring the canonical printout to reproduce the whole file. [Reference binding](parity_cases.py)

## What was measured

- The file inventory contains every Git-tracked `.cu` under `examples/`, `lemma/` and `tests/`. It includes 19 hidden `examples/.lemma/*/candidate.cu` pairs, the attention example, 30 other proposals, 59 content-addressed CUDA fixtures and 8 cumulative-sum regressions. The runtime kernel in `lemma/gpu.py` is embedded Python text. The 28 inline cases exercise the existing float4, dtype and launch-line tests. The training and replay fixtures used by `test_shipped_candidate.py` are already among the 19. Each source path or inline case counts once, including copies that ship in two locations. [Corpus and independent specs](parity_cases.py)
- On 2026-12-07 the harness compiled the original CUDA text twice with NVRTC 13.5.37, generating PTX 9.5 for `sm_120`. It supplied the installed toolkit headers, C++14 and the source kernel names as NVRTC name expressions. The only option changed between modes was `--use_fast_math`. Compilation and the subsequent checks ran on the CPU. The 14 isolated intrinsic probes have their own results and denominator. [Compiler and measurement code](run_parity.py)
- The parser entry point in this checkout is `ptx.read_module`. It receives the entire emitted module. For an accepted module, every instruction in every block of every entry must lower through `lower_ptx.lower`, with branches and returns accounted for by the CFG. A second inventory decodes individual instruction forms inside all emitted entries. For parsed modules the histogram must agree with the CFGs of all entries. The per-entry inventory is diagnostic evidence only. [PTX reader](ptx.py) · [Canonical lowering](lower_ptx.py)
- Each corpus source that fully lowered in this run had a reference and launch binding. Launch metadata comes from the source declarations and Lemma directives, the NVRTC symbol map, or the legacy 256-thread launch convention. The harness reads the applicable saved gather and recurrence specs with a restricted decoder and requires their canonical printout to equal the entire `spec.lm`. Other references come from test programs, content hashes, architecture traces or the stated cumulative-sum equations. CUDA body lifting supplies no expected tensor values. [Reference binding](parity_cases.py) · [Launch convention](../../lemma/gpu.py)
- The symbolic route checks `vc.verify_launches`, which runs `vc.verify` on each launch with the actual grid, block and arguments. These corpus launches supply no hand-written cutpoint invariants. Passing requires store coverage, successful integer checks, the normal bit-certificate gate, and a derived Bend claim for every float verification condition. The comparison uses Lemma's real-number model. By-value sizes take the concrete value the launch passes. Thread-dependent conditions are evaluated exactly over the launch. [Verification conditions](vc.py) · [Symbolic executor](symbolic.py)
- The additional concrete trials use the full launch and one seeded input. They cover the four shipped lookup cases, small architecture proposals, the two small recurrence fixtures, single-entry saved CUDA tests and eligible inline tests. The runner compares every output with the independent reference at `rtol=2e-5`, `atol=2e-6`. Large historical CNNs, the 1,024-row Astra cases and the wide recurrences use the symbolic route. A CPU match is evidence for one input. The first-blocker counts measure the first obstacle on each run, so later verifier requirements can emerge after an earlier one is fixed. [Concrete runner](machine.py)

## Reproduce

Run from the repository root with the Lemma environment, CuPy's NVRTC bindings, CUDA headers and Bend. The recorded run used CPython 3.14.4 and Bend executable SHA-256 `983e306459db3e3a1bc6b8452f964440301d4ec4fb2d8fe4d399b14e5edc3bd4`.

```sh
export PYTHONPATH="$PWD:prototypes/ptx_cfg"
py=/home/sacco/github/lemma/.venv/bin/python
"$py" prototypes/ptx_cfg/run_parity.py --update-report
"$py" prototypes/ptx_cfg/run_parity.py --match step-df5c20d80fdb --entries
"$py" prototypes/ptx_cfg/test_parity.py
```

By default the harness prints the measured tables. `--entries` includes the local instruction result for each CUDA entry in the selected corpus. The snapshot contains the entry breakdown for all multi-entry shipped candidates. Each manifest hashes the ordered records `source-name NUL sha256(PTX) LF`. A compiler or target change can move a refusal to a different stage.

<!-- measurements -->
## Measured coverage

CuPy 14.2.0, NVRTC 13.5, `compute_120`, C++14, 30 seconds per Bend invocation. Paired values give default math / `--use_fast_math`. A single value applies to both builds.

| Corpus | Sources | Emitted entries | Compile | Parse | Lower | CPU trials | CPU matches | Bend proofs |
|---|---|---|---|---|---|---|---|---|
| Shipped candidate/spec pairs | 19 | 63 | 19 | 19 | 19 | 4 | 4 | 0 |
| Other tracked CUDA files | 39 | 126 | 39 | 39 | 39 | 10 | 10 | 2 |
| Saved CUDA tests | 59 | 3658 | 59 | 59 | 59 | 35 | 34 | 20 |
| Inline tests | 28 | 30 | 28 | 28 | 27 | 25 | 11 | 6 |
| Runtime | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| All corpus sources | 146 | 3878 | 146 | 146 | 144 | 74 | 59 | 28 |

The instruction census decoded and lowered every instruction form in **3,876 of 3,878** entry bodies. Module parsing and proof have their own columns above.

Default corpus PTX manifest SHA-256 `a02edbeb031ac53a366201d31760dc46eb934c2e8686179aa6aeb77a3bcab1d9`.

Fast corpus PTX manifest SHA-256 `57defd4ff38ecd69b642ca61030a94f8e92f1e3494bb517c221b1df43597c744`.

## Ranked blockers

Each unproved corpus source contributes once to the first-blocker table in each mode. Ranking uses the sum of those two counts. The scorecard retains the underlying diagnostic.

| First blocker | Default sources | Fast sources |
|---|---|---|
| Reference unavailable | 29 | 29 |
| Typed tensor memory | 20 | 20 |
| Shared-memory phase invariant | 17 | 17 |
| Signed integer certificates | 11 | 11 |
| Launch/spec binding | 10 | 10 |
| Integer range bounds | 7 | 7 |
| Loop cutpoint invariants | 7 | 7 |
| Float predicates | 3 | 3 |
| Float maximum | 2 | 2 |
| Tensor proof | 2 | 2 |
| div.s32 | 2 | 2 |
| or.pred | 2 | 2 |
| Disjoint bits in index arithmetic | 1 | 1 |
| Lower cvt.rni.f32.f32 | 1 | 1 |
| Lower ld.global.b8 | 1 | 1 |
| Vector memory | 1 | 1 |
| not.b32 | 1 | 1 |
| Base-2 exp/log (no real reading) | 0 | 1 |
| launch 2 of 6 (_Z2t1PfPKf): cvt.sat.f32.f32 | 1 | 0 |

| Concrete replay refusal | Default sources | Fast sources |
|---|---|---|
| `concrete output ret differs from its reference` | 4 | 4 |
| `access width in ld.global.b16 %rs1, [%rd6]` | 3 | 3 |
| `access width in ld.global.b16 %rs1, [%rd8]` | 2 | 2 |
| `access width in ld.global.b16 %rs2, [%rd7]` | 2 | 2 |
| `access width in ld.global.b16 %rs1, [%rd7]` | 1 | 1 |
| `access width in ld.global.b64 %rd7, [%rd6]` | 1 | 1 |
| `access width in ld.global.s8 %rs1, [%rd8]` | 1 | 1 |
| `vector access in ld.global.v4.b32 {%r5, %r6, %r7, %r8}, [%rd7]` | 1 | 1 |

### Instruction forms

The census tries each emitted instruction independently, including instructions after the first refusal and instructions in multi-entry modules. Source counts count an affected translation unit once. Site counts count static instruction occurrences. The probe columns include forms seen only in the isolated math experiment.

| Refused spelling | Sources D | Sources F | Sites D | Sites F | Probes D | Probes F |
|---|---|---|---|---|---|---|
| `cvt.rni.f32.f32` | 1 | 1 | 1 | 1 | 1 | 1 |
| `ld.global.b8` | 1 | 1 | 1 | 1 | 0 | 0 |
| `cvt.rzi.ftz.s32.f32` | 0 | 1 | 0 | 1 | 0 | 0 |
| `cvt.rzi.s32.f32` | 1 | 0 | 1 | 0 | 0 | 0 |

### CUDA math intrinsics

Call sites count literal CUDA calls outside comments. Each probe compiles a separate one-element kernel with independent pointer inputs. The PTX columns list distinct compute instructions in emission order, omitting parameter, address-conversion and memory traffic. Probes are outside the corpus totals.

| Intrinsic | Sources | Call sites | Default PTX | Fast PTX | First refusal or proof |
|---|---|---|---|---|---|
| `fmaxf` | 43 | 300 | `max.f32` | `max.ftz.f32` | `max.f32 (a Max needs the reduction form)` |
| `expf` | 33 | 272 | `fma.rn.f32` `cvt.sat.f32.f32` `mov.b32` `fma.rm.f32` `add.f32` `neg.f32` `shl.b32` `ex2.approx.ftz.f32` `mul.f32` | `mul.ftz.f32` `ex2.approx.ftz.f32` | Default `cvt.sat.f32.f32`<br>Fast `ex2.f32: no exact real reading (Lemma has no base-2 exp or log)` |
| `sqrtf` | 30 | 129 | `sqrt.rn.f32` | `sqrt.approx.ftz.f32` | 1 Bend claim |
| `logf` | 5 | 5 | `setp.lt.f32` `mul.f32` `selp.f32` `add.s32` `and.b32` `sub.s32` `cvt.rn.f32.s32` `fma.rn.f32` `add.f32` `setp.gt.u32` `setp.eq.f32` | `lg2.approx.ftz.f32` `mul.ftz.f32` | Default `a float comparison`<br>Fast `lg2.f32: no exact real reading (Lemma has no base-2 exp or log)` |
| `__float2half` | 4 | 5 | `cvt.rn.f16.f32` | `cvt.rn.f16.f32` | `VC memory has no typed tensor contract for out (__half)` |
| `__half2float` | 4 | 4 | `cvt.f32.f16` | `cvt.f32.f16` | `VC memory has no typed tensor contract for x (__half)` |
| `__bfloat162float` | 3 | 4 | `cvt.f32.bf16` | `cvt.f32.bf16` | `VC memory has no typed tensor contract for x (__nv_bfloat16)` |
| `__hmul` | 3 | 3 | `mul.f16` | `mul.f16` | `VC memory has no typed tensor contract for out (__half)` |
| `__float2bfloat16` | 2 | 2 | `cvt.rn.bf16.f32` | `cvt.rn.bf16.f32` | `VC memory has no typed tensor contract for out (__nv_bfloat16)` |
| `__float2bfloat16_rn` | 1 | 1 | `cvt.rn.bf16.f32` | `cvt.rn.bf16.f32` | `VC memory has no typed tensor contract for out (__nv_bfloat16)` |
| `__float2half_rn` | 1 | 1 | `cvt.rn.f16.f32` | `cvt.rn.f16.f32` | `VC memory has no typed tensor contract for out (__half)` |
| `__hadd` | 1 | 1 | `add.f16` | `add.f16` | `VC memory has no typed tensor contract for out (__half)` |
| `rintf` | 1 | 1 | `cvt.rni.f32.f32` | `cvt.rni.f32.f32` | `%entry: unsupported instruction cvt.rni.f32.f32 %r2, %r1` |
| `rsqrtf` | 0 | 0 | `rsqrt.approx.f32` | `rsqrt.approx.ftz.f32` | 1 Bend claim |

## Source scorecard

A dash marks a stage that did not run. The CPU column records one complete concrete launch and reference comparison for the selected replay cases. The Bend column requires every store verification condition to return a derived claim. First refusals are shown in execution order for the proof pipeline, with separate CPU diagnostics when they differ.

### Shipped candidate/spec pairs

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `examples/.lemma/arrive-b67d714d63a6/candidate.cu` | 1 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for token (int)` |
| `examples/.lemma/arrive-ff0e41a9200d/candidate.cu` | 1 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for token (int)` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | 9 | pass | pass | pass | — | fail | `launch 1 of 9 (_Z5norm1PfPKfS1_): a load of _ZZ5norm1PfPKfS1_E3sq1 in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | 8 | pass | pass | pass | — | fail | `launch 1 of 8 (_Z5norm1PfPKfS1_): a load of _ZZ5norm1PfPKfS1_E3sq1 in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | 10 | pass | pass | pass | — | fail | `buffer pd is neither a spec input nor a spec definition` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | 9 | pass | pass | pass | — | fail | `launch 1 of 9 (_Z5norm1PfPKfS1_): a load of _ZZ5norm1PfPKfS1_E3sq1 in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/decode_at-442d9d51a52c/candidate.cu` | 1 | pass | pass | pass | — | fail | `VC memory has no typed tensor contract for position (int)` |
| `examples/.lemma/embed-3572cf96a917/candidate.cu` | 1 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for tokens (int)` |
| `examples/.lemma/embed-361c90cce049/candidate.cu` | 1 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for tokens (int)` |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | 3 | pass | pass | pass | — | fail | `VC memory has no typed tensor contract for chosen (int)` |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | 4 | pass | pass | pass | — | fail | `buffer hd is neither a spec input nor a spec definition` |
| `examples/.lemma/gated-58836fb00129/candidate.cu` | 1 | pass | pass | pass | — | fail | `cycle at $L__BB0_6 without a cutpoint invariant` |
| `examples/.lemma/lif-2f31af185510/candidate.cu` | 1 | pass | pass | pass | — | fail | `a float comparison` |
| `examples/.lemma/logits-13ec27d565d7/candidate.cu` | 2 | pass | pass | pass | — | fail | `launch 1 of 2 (_Z10final_normPfPKfS1_): a load of _ZZ10final_normPfPKfS1_E3sqh in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/logits-1b1b12e3d439/candidate.cu` | 2 | pass | pass | pass | — | fail | `launch 1 of 2 (_Z10final_normPfPKfS1_): a load of _ZZ10final_normPfPKfS1_E3sqh in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/logits-3195ab56515f/candidate.cu` | 2 | pass | pass | pass | — | fail | `launch 1 of 2 (_Z10final_normPfPKfS1_): a load of _ZZ10final_normPfPKfS1_E3sqh in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/logits-697c4fe88c89/candidate.cu` | 2 | pass | pass | pass | — | fail | `launch 1 of 2 (_Z10final_normPfPKfS1_): a load of _ZZ10final_normPfPKfS1_E3sqh in phase 1, for which no invariant says what it holds` |
| `examples/.lemma/replay-d8be962d093e/candidate.cu` | 1 | pass | pass | pass | — | fail | `a load of _ZZ6replayPfPKfS1_S1_S1_S1_S1_S1_iE2wd in phase 7, for which no invariant says what it holds` |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | 4 | pass | pass | pass | — | fail | `buffer partial is neither a spec input nor a spec definition` |

### Other tracked CUDA files

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `examples/attention_10k/attend.cu` | 1 | pass | pass | pass | — | fail | `max.f32 (a Max needs the reduction form)` |
| `examples/proposals/codex/attention_pool.cu` | 1 | pass | pass | pass | pass | fail | `a load of _ZZ14attention_poolPfPKfS1_E2t0 in phase 1, for which no invariant says what it holds` |
| `examples/proposals/codex/image_resnet.cu` | 5 | pass | pass | pass | — | fail | `launch 1 of 5 (_Z9stem_reluPfPKfS1_): negative immediate in a natural-number certificate` |
| `examples/proposals/codex/linear_readout.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `examples/proposals/codex/mnist_mlp.cu` | 2 | pass | pass | pass | — | fail | `buffer hidden_parts is neither a spec input nor a spec definition` |
| `examples/proposals/codex/residual_mlp.cu` | 1 | pass | pass | pass | pass | fail | `-7*(9363*tx // 65536) + tx may leave the u16 range [-14, 20]` |
| `examples/proposals/codex/temporal_conv.cu` | 1 | pass | pass | pass | pass | fail | `-20*(205*(tx // 4) // 1024) + 4*(tx // 4) may leave the u16 range [-20, 36]` |
| `examples/proposals/codex/transformer_encoder.cu` | 7 | pass | pass | pass | — | fail | `buffer partial is neither a spec input nor a spec definition` |
| `examples/proposals/fused/attention_pool.cu` | 1 | pass | pass | pass | pass | fail | `a load of _ZZ14attention_poolPfPKfS1_E6weight in phase 2, for which no invariant says what it holds` |
| `examples/proposals/fused/image_resnet.cu` | 1 | pass | pass | pass | — | fail | `-14*((18725*(tx // 2) // 65536) // 2) + tx may leave the u16 range [-1022, 1023]` |
| `examples/proposals/fused/lenet_mnist.cu` | 1 | pass | pass | pass | — | fail | `a load of _ZZ11lenet_mnistPfPKfS1_S1_S1_S1_S1_S1_S1_S1_S1_S1_E2h4 in phase 4, for which no invariant says what it holds` |
| `examples/proposals/fused/linear_readout.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `examples/proposals/fused/mnist_mlp.cu` | 1 | pass | pass | pass | — | fail | `cycle at $L__BB0_1 without a cutpoint invariant` |
| `examples/proposals/fused/residual_mlp.cu` | 1 | pass | pass | pass | pass | fail | `a load of _ZZ12residual_mlpPfPKfS1_S1_S1_E3hid in phase 1, for which no invariant says what it holds` |
| `examples/proposals/fused/temporal_conv.cu` | 1 | pass | pass | pass | pass | fail | `-20*(205*(tx // 4) // 1024) + 4*(tx // 4) may leave the u16 range [-20, 36]` |
| `examples/proposals/fused/transformer_encoder.cu` | 7 | pass | pass | pass | — | fail | `buffer part is neither a spec input nor a spec definition` |
| `examples/proposals/historical/image_resnet.cu` | 7 | pass | pass | pass | — | fail | `launch 1 of 7 (_Z2t1PfPKfS1_): negative immediate in a natural-number certificate` |
| `examples/proposals/historical/lenet_mnist.cu` | 7 | pass | pass | pass | — | fail | `launch 1 of 7 (_Z2t2PfPKfS1_S1_): (-24*((715827883*((183251938048*bx + 715827883*tx // 4294967296) // 4) // 4294967296) // 4) + (4*((183251938048*bx + 715827883*tx // 4294967296) // 4) + 256*bx + tx // 28)) % 28 of a value that may be negative` |
| `examples/proposals/historical/mnist_mlp.cu` | 2 | pass | pass | pass | — | fail | `launch 1 of 2 (_Z2t3PfPKfS1_S1_): cycle at $L__BB0_2 without a cutpoint invariant` |
| `examples/proposals/historical/transformer_encoder.cu` | 22 | pass | pass | pass | — | fail | `launch 2 of 22 (_Z2t1PfPKfS1_): negative immediate in a natural-number certificate` |
| `examples/proposals/kv_cache/decode_at_8.cu` | 5 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `examples/proposals/kv_cache/replay_2.cu` | 5 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `examples/proposals/kv_cache/replay_5.cu` | 5 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `examples/proposals/kv_cache/replay_8.cu` | 5 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `examples/proposals/kv_cache/replay_n.cu` | 5 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `examples/proposals/recurrence/cumsum_astra.cu` | 1 | pass | pass | pass | — | fail | `not.b32` |
| `examples/proposals/recurrence/cumsum_n.cu` | 1 | pass | pass | pass | pass | fail | `cycle at $L__BB0_10 without a cutpoint invariant` |
| `examples/proposals/recurrence/gated_wide.cu` | 1 | pass | pass | pass | — | fail | `cycle at $L__BB0_6 without a cutpoint invariant` |
| `examples/proposals/recurrence/lif_wide.cu` | 1 | pass | pass | pass | — | fail | `a float comparison` |
| `examples/proposals/recurrence/smooth_n.cu` | 1 | pass | pass | pass | pass | fail | `cycle at $L__BB0_10 without a cutpoint invariant` |
| `examples/proposals/transformer_replay_3.cu` | 16 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/false_negatives/astra_cumsum/call13.cu` | 1 | pass | pass | pass | — | fail | `div.s32` |
| `tests/false_negatives/astra_cumsum/call14.cu` | 1 | pass | pass | pass | — | fail | `div.s32` |
| `tests/false_negatives/astra_cumsum/call16.cu` | 1 | pass | pass | pass | — | fail | `a load of _ZZ5cumulPfPKfiE4part in phase 1, for which no invariant says what it holds` |
| `tests/false_negatives/astra_cumsum/call19.cu` | 1 | pass | pass | pass | — | fail | `or.pred` |
| `tests/false_negatives/astra_cumsum/call23.cu` | 1 | pass | pass | pass | — | fail | `or.pred` |
| `tests/false_negatives/astra_cumsum/call5.cu` | 1 | pass | pass | pass | — | fail | `a load of _ZZ5cumulPfPKfiE4part in phase 1, for which no invariant says what it holds` |
| `tests/false_negatives/astra_cumsum/call6.cu` | 2 | pass | pass | pass | — | fail | `buffer chunks is neither a spec input nor a spec definition` |
| `tests/false_negatives/astra_cumsum/call9.cu` | 1 | pass | pass | pass | — | fail | `negative immediate in a natural-number certificate` |

### Saved CUDA tests

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `tests/cuda/0153e78fb7bb36a3.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/079cd9d56f35bc13.cu` | 27 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/0932fc3541b56dd8.cu` | 24 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/0bcfe229e9fe5b32.cu` | 13 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/0fd0ee79ce32d217.cu` | 528 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/10782fc6aef5ccbc.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/12394ba19c3b4ca6.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/13bf9cab1f91a9af.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/1e7869b4d54314eb.cu` | 9 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/2eb76c32b953c1dd.cu` | 2 | pass | pass | pass | pass | fail | `launch 1 of 2 (_Z2t0PfPKf): -8*((715827883*tx // 2147483648) // 8) + (715827883*tx // 2147483648) may leave the u32 range [-80, 85]` |
| `tests/cuda/302d5713471e2ec2.cu` | 4 | pass | pass | pass | pass | fail | `launch 1 of 4 (_Z4ret0PfPKfS1_): negative coefficient in -3*(715827883*tx // 2147483648) + tx` |
| `tests/cuda/335e05dc84e9e6d9.cu` | 1696 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/346b61b8af2c6fcf.cu` | 1 | pass | pass | pass | pass | fail | `negative immediate in a natural-number certificate` |
| `tests/cuda/3ae1295d7b74010c.cu` | 4 | pass | pass | pass | pass | fail | `store_0: bend rejected the proof of eq_store_0` |
| `tests/cuda/3b68c15d4b68e02d.cu` | 2 | pass | pass | pass | pass | pass | 2 Bend claims |
| `tests/cuda/3d36382bcdaa9557.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/3f3e6af88687ed3a.cu` | 3 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/3ffb31ef8ce4ac63.cu` | 1 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for y (int)` |
| `tests/cuda/46c2d5ccee3b52bd.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/48e26f2cfa92b89a.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/49f7a5ef9ac954f8.cu` | 30 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/4f0b5b3abf382e7c.cu` | 12 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for y (int)` |
| `tests/cuda/59b377aab1a41628.cu` | 21 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/5bc9e448f24b0296.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/5db5424388755937.cu` | 10 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for y (int)` |
| `tests/cuda/5f16ed5e0f88139f.cu` | 3 | pass | pass | pass | pass | pass | 3 Bend claims |
| `tests/cuda/600a5fd7e60c20bb.cu` | 124 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/61c01950f02cddfe.cu` | 2 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/66bdfc0808df8926.cu` | 15 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/67229c50ced98c53.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/69be5a58d7437711.cu` | 123 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/6a2484b3b4933889.cu` | 1 | pass | pass | pass | pass | fail | `negative immediate in a natural-number certificate` |
| `tests/cuda/6a74125190a2ed20.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/706fde1bccc7594d.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/76ca647b1d3ba206.cu` | 1 | pass | pass | pass | pass | fail | `a float comparison` |
| `tests/cuda/7871d736a9723d5f.cu` | 4 | pass | pass | pass | pass | fail | `launch 1 of 4 (_Z2t0PfPKfS1_): negative immediate in a natural-number certificate` |
| `tests/cuda/7ee9be3f7fe49331.cu` | 6 | pass | pass | pass | pass | fail | `launch 1 of 6 (_Z2t0PfPKf): max.f32 (a Max needs the reduction form)` |
| `tests/cuda/8220e2ce2df1ceec.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/929418c2a15ccdf5.cu` | 6 | pass | pass | pass | pass | fail | `launch 5 of 6 (_Z2t4PfPKfS1_): negative immediate in a natural-number certificate` |
| `tests/cuda/92efbecc18589ee7.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/962df05d4bb45fcb.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/962f5a56d247f30e.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/9d9bd213517abc60.cu` | 3 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/a9a5456e6e9987b0.cu` | 12 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/b0e5788109f15ce5.cu` | 101 | pass | pass | pass | — | fail | `101 launches exceed the per-source budget of 64` |
| `tests/cuda/c3645c73f2af05a7.cu` | 18 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/c69d26eda33c95d6.cu` | 528 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/c87bc786c2d3d6ee.cu` | 6 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/cc35b8ced3323db3.cu` | 4 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/d0319c2411d9f165.cu` | 2 | pass | pass | pass | pass | fail | `launch 1 of 2 (_Z2t0PfPKf): -12*((715827883*tx // 4294967296) // 2) + tx may leave the u32 range [-252, 255]` |
| `tests/cuda/d15e2d4371dcfb10.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/d85685c70dc0c762.cu` | 9 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/eb919197c25374ef.cu` | 123 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/ed8adc930df8048a.cu` | 6 | pass | pass | pass | fail | fail | Default `launch 2 of 6 (_Z2t1PfPKf): cvt.sat.f32.f32`<br>CPU `concrete output ret differs from its reference`<br>Fast `launch 2 of 6 (_Z2t1PfPKf): ex2.f32: no exact real reading (Lemma has no base-2 exp or log)`<br>CPU `concrete output ret differs from its reference` |
| `tests/cuda/f234f65728da0eb2.cu` | 124 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/f963415692c769d9.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/cuda/f967b821adb7f585.cu` | 31 | pass | pass | pass | — | fail | `no independent tensor spec bound to this source` |
| `tests/cuda/fa1330b112195b32.cu` | 1 | pass | pass | pass | pass | fail | `negative immediate in a natural-number certificate` |
| `tests/cuda/fdd9c204074f17c0.cu` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |

### Inline tests

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `tests/test_float4.py::DOT` | 1 | pass | pass | pass | fail | fail | `vector access in ld.global.v4.b32 {%r5, %r6, %r7, %r8}, [%rd7]` |
| `tests/test_float4.py::SCALAR` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/test_dtypes.py::HALF_DOT` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for x (__half)`<br>CPU `access width in ld.global.b16 %rs2, [%rd7]` |
| `tests/test_dtypes.py::LOOKUP[signed char]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for ids (signed char)`<br>CPU `access width in ld.global.s8 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[unsigned char]` | 1 | pass | pass | fail | — | — | `%entry: unsupported operands ld.global.b8 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[short]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for ids (short)`<br>CPU `access width in ld.global.b16 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[unsigned short]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for ids (unsigned short)`<br>CPU `access width in ld.global.b16 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[int]` | 1 | pass | pass | pass | pass | fail | `VC memory has no typed tensor contract for ids (int)` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[0]` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[1]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for ret (__half)`<br>CPU `access width in ld.global.b16 %rs2, [%rd7]` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[2]` | 1 | pass | pass | pass | fail | pass | 1 Bend claim<br>CPU `concrete output ret differs from its reference` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[3]` | 1 | pass | pass | pass | fail | pass | 1 Bend claim<br>CPU `concrete output ret differs from its reference` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[4]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for x (__nv_bfloat16)`<br>CPU `access width in ld.global.b16 %rs1, [%rd6]` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[5]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for ret (double)`<br>CPU `access width in ld.global.b64 %rd7, [%rd6]` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[6]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for x (half)`<br>CPU `access width in ld.global.b16 %rs1, [%rd6]` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[7]` | 1 | pass | pass | pass | fail | pass | 1 Bend claim<br>CPU `concrete output ret differs from its reference` |
| `tests/test_dtypes.py::test_the_older_cuda_form_reads_every_floating_type_as_reals[0]` | 1 | pass | pass | pass | pass | pass | 1 Bend claim |
| `tests/test_dtypes.py::test_the_older_cuda_form_reads_every_floating_type_as_reals[1]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for ret (__half)`<br>CPU `access width in ld.global.b16 %rs1, [%rd7]` |
| `tests/test_dtypes.py::test_the_older_cuda_form_reads_every_floating_type_as_reals[2]` | 1 | pass | pass | pass | fail | fail | `VC memory has no typed tensor contract for x (__nv_bfloat16)`<br>CPU `access width in ld.global.b16 %rs1, [%rd6]` |
| `tests/test_kernels.py::MATVEC` | 1 | pass | pass | pass | pass | fail | `cycle at $L__BB0_1 without a cutpoint invariant` |
| `tests/test_kernels.py::TILED` | 1 | pass | pass | pass | pass | fail | `a load of _ZZ2mmPfPKfS1_E1a in phase 1, for which no invariant says what it holds` |
| `tests/test_kernels.py::TILED_2D` | 1 | pass | pass | pass | pass | fail | `or of [(tx % 4) + 8*(tx // 4), 4*(bx % 2)] that is not an addition` |
| `tests/test_kernels.py::TWO_COLUMNS` | 1 | pass | pass | pass | pass | fail | `store_1: bend rejected the proof of eq_store_1` |
| `tests/test_kernels.py::REGISTERS` | 1 | pass | pass | pass | pass | fail | `a load of _ZZ2mmPfPKfS1_E2zs in phase 1, for which no invariant says what it holds` |
| `tests/test_kernels.py::PARTS` | 2 | pass | pass | pass | — | fail | `buffer part is neither a spec input nor a spec definition` |
| `tests/test_kernels.py::PADDED` | 1 | pass | pass | pass | pass | fail | `a load of _ZZ2mmPfPKfS1_E2zs in phase 1, for which no invariant says what it holds` |
| `tests/test_kernels.py::WIDE` | 1 | pass | pass | pass | pass | fail | `negative immediate in a natural-number certificate` |
| `tests/test_kernels.py::SIZED[n=5]` | 2 | pass | pass | pass | — | fail | `buffer part is neither a spec input nor a spec definition` |

### Runtime

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `lemma/gpu.py::_AS_INDEX` | 1 | pass | pass | fail | — | — | `%after2: unsupported instruction cvt.rni.f32.f32 %r8, %r2` |

### Entry-level instruction diagnostics

All listed entries inherit their source's module verdict. Each cell below gives the first instruction refusal observed inside that entry, or `decoded` if every local instruction form lowered. Use `--entries` for the listing across the full corpus.

<details><summary>Entry names and first instruction refusals</summary>

| Source | CUDA entry | Default | Fast |
|---|---|---|---|
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `norm1` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `project` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `rotate` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `attend` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `mix` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `attention_out` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `norm2` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `route` | decoded | decoded |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `choose` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `norm1` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `project` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `write_cache` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `attend` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `mix` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `attention_out` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `route` | decoded | decoded |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `choose` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `norm1` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `project` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `rotate` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `attend` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `mix` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `attention_out` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `norm2` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `hidden` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `down_parts` | decoded | decoded |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `down` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `norm1` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `project` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `write_cache` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `attend` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `mix` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `attention_out` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `norm2` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `hidden` | decoded | decoded |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `down` | decoded | decoded |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | `hidden` | decoded | decoded |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | `weigh` | decoded | decoded |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | `mixture` | decoded | decoded |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `hidden` | decoded | decoded |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `weigh` | decoded | decoded |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `widen_parts` | decoded | decoded |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `mixture` | decoded | decoded |
| `examples/.lemma/logits-13ec27d565d7/candidate.cu` | `final_norm` | decoded | decoded |
| `examples/.lemma/logits-13ec27d565d7/candidate.cu` | `unembed` | decoded | decoded |
| `examples/.lemma/logits-1b1b12e3d439/candidate.cu` | `final_norm` | decoded | decoded |
| `examples/.lemma/logits-1b1b12e3d439/candidate.cu` | `unembed` | decoded | decoded |
| `examples/.lemma/logits-3195ab56515f/candidate.cu` | `final_norm` | decoded | decoded |
| `examples/.lemma/logits-3195ab56515f/candidate.cu` | `unembed` | decoded | decoded |
| `examples/.lemma/logits-697c4fe88c89/candidate.cu` | `final_norm` | decoded | decoded |
| `examples/.lemma/logits-697c4fe88c89/candidate.cu` | `unembed` | decoded | decoded |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `hidden_partials` | decoded | decoded |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `network_step` | decoded | decoded |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `update_moments` | decoded | decoded |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `update_parameters` | decoded | decoded |

</details>

<!-- end measurements -->

## Checklist for retiring the CUDA readers

1. [ ] **Read and compose complete modules.** *Done this round: every module parses; ordered launches with spec-named intermediates compose (`vc.verify_launches`). Open: device functions and calls, intermediate buffers that are not spec tensors (`partial`, `pd`, `hd`), in-place updates.* Preserve module-scope declarations, each entry's symbol and parameter layout, shared allocations, device functions and calls. Bind the ordered launch plan, intermediate buffer lifetimes and in-place updates. Use the four-entry training step and the two-launch `PARTS` and `SIZED` tests as acceptance cases. A module pass should include every launch needed for the final outputs. [Reader](ptx.py) · [Current launch plan](../../lemma/kernels.py)
2. [ ] **Prove the launch bounds and integer memory model.** *Done this round: by-value sizes and exact thread-dependent guards on loop-free paths. Open: guards before loops, signed and division rewrites.* Bind by-value sizes to named spec dimensions. Carry lane predicates through tail returns, model bounded index loads, and prove signed narrowing, masks and constant-division rewrites over the path's actual range. The guards and by-value sizes that were first refusals in 19 and 14 sources before this round now pass; the saved legacy tests they blocked prove, and the recurrences moved on to loop invariants. Check the legacy six-element reduction in its actual 256-thread block, both embedding shapes, and the same recurrence CUDA at multiple values of `n`. [Integer domain](symbolic.py) · [Bit certificates](bitproof.py)
3. [ ] **Generate and check loop and shared-memory invariants.** Provide loop heads, trip counts, carried registers, and per-barrier tile contents from a checked proposal. Prove convergence, memory bounds, unique writers and complete output coverage, including guarded stores. Exercise the MATVEC backedge, padded and register-tiled products, and the Astra cumulative sums. Derive a reusable tensor program with intermediate definitions in scope for the store proof. Both linear-readout proposals now prove, with the intermediate `t0` inlined into the store claim. [VCs](vc.py) · [Tiled tests](../../tests/test_kernels.py) · [Cumulative-sum regressions](../../tests/false_negatives/test_astra_cumsum.py)
4. [ ] **Give math instructions a checked interpretation for each compiler mode.** *Done this round: `.ftz`, `.approx`, f16/bf16/f64 and float conversions read as reals; 144 of 146 modules lower in both modes. Open: base-2 exp/log (`expf`, `logf`), float comparisons and `max`, the default `expf` bit tricks.* Default `expf` already contains a flush-to-zero approximate exponential in all 33 sources that call it. Fast math emitted `.ftz` arithmetic (`add.ftz.f32` in 106 sources), which now lowers and reads as reals. Model float predicates, rounding modes, saturation and libdevice sequences, and state the relationship between approximate operations and the spec. The default `sqrtf` probe proves a real square root. The fast `sqrtf` probe and both `rsqrtf` probes now prove as the real square root and its reciprocal. Check the intrinsic probes and the compiled attention/softmax modules under both flags. [Lowerer](lower_ptx.py) · [Operation domains](uop.py)
5. [ ] **Preserve tensor element and vector semantics.** Connect scalar and vector widths to the actual buffer element type, alignment and bounds. Cover byte and halfword indices, float4, fp16, bf16 and fp64 arithmetic and conversions. Compare the scalar and vector dot products against the same spec, retain refusals for type punning and for unsupported device allocations, and rerun the stem and MMA mutation suites. [Float4 tests](../../tests/test_float4.py) · [Dtype tests](../../tests/test_dtypes.py) · [Stem](STEM_REPORT.md) · [MMA convolution](CONV3X3_REPORT.md)
6. [ ] **Wire the proved artifact into admission and execution.** Return the candidate `Program`, launch plan, certificate and claim from the PTX route. Bind cache entries to the compiled artifact, target, flags, launch ABI and spec. Load the checked PTX in `GpuProgram` and test both the parameter-block and CuPy launch paths. Replace the two source-reader dispatches in verification and the agent workspace, and migrate the launch/size metadata, legacy signatures, element types, reserved names, shared exception types and availability checks. Run strict admission, CPU/GPU output, cache replay and negative/mutation tests before removing `clang.py`, `cuda.py`, `libclang_tree.py` and the libclang dependency. [Admission](../../lemma/verify.py) · [Agent checks](../../lemma/agent_workspace.py) · [GPU launcher](../../lemma/gpu.py) · [Package dependencies](../../pyproject.toml)

The 26 tracked CUDA files under `prototypes/ptx_cfg/` are development fixtures for the PTX experiments, including deliberately incorrect kernels. The unified prototype has its own verification suite. All ten requested scripts and `test_parity.py` passed after this round, including the new negative tests for multi-entry composition, by-value sizes and thread guards. The six-CTA stem run checked 124,684 closed word equations, all 2,916 stencil coordinates and both traced outputs in Bend. The two-CTA convolution checked both residual modes under its bf16 MMA contract. These fixed-launch results use their existing proof evidence and are outside the 146-source denominator. [Stem verification](STEM_REPORT.md) · [Convolution verification](CONV3X3_REPORT.md)
