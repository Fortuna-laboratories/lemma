# Compiled CUDA parity with Lemma's source readers

**Bend proved 2 of 146 corpus sources with default math and 0 with fast math.** The two successes were the scalar dot product from `test_float4.py` and the float32 multiplication by 0.5 from `test_dtypes.py`. Of the 19 shipped candidate/spec pairs, 8 passed the whole-module reader, 6 lowered completely, and 4 matched their specs in a concrete CPU launch with default math. All 19 still have a proof blocker. The largest one is the single-entry reader, which stops 11 of those candidates before lowering.

The shipped training step illustrates the cost of that limit. The current CUDA route proves and executes it. NVRTC emits four entries, and the PTX reader refuses the module. The single-entry transformer replay gets further and stops at `ex2.approx.ftz.f32`. The untyped training and CPU replay tests, the float4 and mixed-precision dot proofs, the tiled matrix-product proof, and the hand-built legacy reader test all passed on this branch. Those six checks establish specific points of comparison with the source readers. [Shipped candidate tests](../../tests/test_shipped_candidate.py) · [Float4](../../tests/test_float4.py) · [Dtypes](../../tests/test_dtypes.py) · [Tiled product](../../tests/test_kernels.py) · [Legacy form](../../tests/test_cuda.py)

The two positive results are fixed-launch store proofs. Production admission still needs a candidate `Program` and launch plan for the complete module. [Source scorecard](#source-scorecard) · [Ranked blockers](#ranked-blockers) · [Retirement checklist](#checklist-for-retiring-the-cuda-readers)

## What was measured

- The file inventory contains every Git-tracked `.cu` under `examples/`, `lemma/` and `tests/`. It includes 19 hidden `examples/.lemma/*/candidate.cu` pairs, the attention example, 30 other proposals, 59 content-addressed CUDA fixtures and 8 cumulative-sum regressions. The runtime kernel in `lemma/gpu.py` is embedded Python text. The 28 inline cases exercise the existing float4, dtype and launch-line tests. The training and replay fixtures used by `test_shipped_candidate.py` are already among the 19. Each source path or inline case counts once, including copies that ship in two locations. [Corpus and independent specs](parity_cases.py)
- On 2026-12-07 the harness compiled the original CUDA text twice with NVRTC 13.5.37, generating PTX 9.5 for `sm_120`. It supplied the installed toolkit headers, C++14 and the source kernel names as NVRTC name expressions. The only option changed between modes was `--use_fast_math`. Compilation and the subsequent checks ran on the CPU. The 14 isolated intrinsic probes have their own results and denominator. [Compiler and measurement code](run_parity.py)
- The parser entry point in this checkout is `ptx.read`. It receives the entire emitted module. For an accepted CFG, every instruction in every block must lower through `lower_ptx.lower`, with branches and returns accounted for by the CFG. A second inventory decodes individual instruction forms inside all emitted entries, including refused modules. For parsed modules the histogram must agree with the CFG. The per-entry inventory is diagnostic evidence only. [PTX reader](ptx.py) · [Canonical lowering](lower_ptx.py)
- Each corpus source that fully lowered in this run had a reference and launch binding. Launch metadata comes from the source declarations and Lemma directives, the NVRTC symbol map, or the legacy 256-thread launch convention. The harness reads the applicable saved gather and recurrence specs with a restricted decoder and requires their canonical printout to equal the entire `spec.lm`. Other references come from test programs, content hashes, architecture traces or the stated cumulative-sum equations. CUDA body lifting supplies no expected tensor values. [Reference binding](parity_cases.py) · [Launch convention](../../lemma/gpu.py)
- The symbolic route checks `vc.verify` with the actual grid, block and arguments. These corpus launches supply no hand-written cutpoint invariants. Passing requires store coverage, successful integer checks, the normal bit-certificate gate, and a derived Bend claim for every float verification condition. The comparison uses Lemma's real-number model. The scalar-size diagnostic reports the concrete value known to the caller. [Verification conditions](vc.py) · [Symbolic executor](symbolic.py)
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
| Shipped candidate/spec pairs | 19 | 63 | 19 | 8 | 6 / 2 | 4 / 2 | 4 / 2 | 0 |
| Other tracked CUDA files | 39 | 126 | 39 | 24 | 21 / 0 | 8 / 0 | 8 / 0 | 0 |
| Saved CUDA tests | 59 | 3658 | 59 | 23 | 23 / 3 | 23 / 3 | 23 / 3 | 0 |
| Inline tests | 28 | 30 | 28 | 26 | 17 / 4 | 17 / 4 | 11 / 1 | 2 / 0 |
| Runtime | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| All corpus sources | 146 | 3878 | 146 | 82 | 67 / 9 | 52 / 9 | 46 / 6 | 2 / 0 |

The instruction census decoded and lowered every instruction form in **3,604 of 3,878 / 166 of 3,878** entry bodies. Module parsing and proof have their own columns above.

Default corpus PTX manifest SHA-256 `a02edbeb031ac53a366201d31760dc46eb934c2e8686179aa6aeb77a3bcab1d9`.

Fast corpus PTX manifest SHA-256 `57defd4ff38ecd69b642ca61030a94f8e92f1e3494bb517c221b1df43597c744`.

## Ranked blockers

Each unproved corpus source contributes once to the first-blocker table in each mode. Ranking uses the sum of those two counts. The scorecard retains the underlying diagnostic.

| First blocker | Default sources | Fast sources |
|---|---|---|
| Multi-entry module | 64 | 64 |
| Lower add.ftz.f32 | 0 | 30 |
| Lower fma.rn.ftz.f32 | 0 | 22 |
| Thread-dependent branch | 19 | 1 |
| Scalar size parameters | 14 | 0 |
| Lower mul.ftz.f32 | 0 | 10 |
| Integer operations on loaded tensor data | 5 | 3 |
| Lower cvt.rn.f16.f32 | 4 | 4 |
| Signed integer certificates | 5 | 2 |
| Typed scalar memory | 4 | 3 |
| Lower ex2.approx.ftz.f32 | 5 | 0 |
| Shared-memory phase invariant | 5 | 0 |
| Integer range bounds | 4 | 0 |
| Lower cvt.f32.f16 | 2 | 2 |
| Intermediate tensors in store claims | 2 | 0 |
| Loop cutpoint invariants | 2 | 0 |
| Lower ld.global.b8 | 1 | 1 |
| Lower mul.bf16 | 1 | 1 |
| Lower mul.f64 | 1 | 1 |
| Disjoint bits in index arithmetic | 1 | 0 |
| Float predicates | 1 | 0 |
| Lower setp.gt.ftz.f32 | 0 | 1 |
| Lower setp.leu.f32 | 1 | 0 |
| Lower setp.leu.ftz.f32 | 0 | 1 |
| Tensor proof | 1 | 0 |
| Vector memory | 1 | 0 |
| cvt.bf16.f32 | 1 | 0 |

| Concrete replay refusal | Default sources | Fast sources |
|---|---|---|
| `access width in ld.global.b16 %rs1, [%rd8]` | 2 | 2 |
| `access width in ld.global.s8 %rs1, [%rd8]` | 1 | 1 |
| `access width in ld.global.b16 %rs1, [%rd6]` | 1 | 0 |
| `bf16 conversion in the concrete runner` | 1 | 0 |
| `vector access in ld.global.v4.b32 {%r5, %r6, %r7, %r8}, [%rd7]` | 1 | 0 |

### Instruction forms

The census tries each emitted instruction independently, including instructions after the first refusal and instructions in multi-entry modules. Source counts count an affected translation unit once. Site counts count static instruction occurrences. The probe columns include forms seen only in the isolated math experiment.

| Refused spelling | Sources D | Sources F | Sites D | Sites F | Probes D | Probes F |
|---|---|---|---|---|---|---|
| `add.ftz.f32` | 0 | 106 | 0 | 5410 | 0 | 0 |
| `mul.ftz.f32` | 0 | 79 | 0 | 1574 | 0 | 2 |
| `ex2.approx.ftz.f32` | 33 | 33 | 279 | 287 | 1 | 1 |
| `fma.rn.ftz.f32` | 0 | 64 | 0 | 5761 | 0 | 0 |
| `max.ftz.f32` | 0 | 43 | 0 | 778 | 0 | 1 |
| `div.approx.ftz.f32` | 0 | 36 | 0 | 591 | 0 | 0 |
| `sub.ftz.f32` | 0 | 36 | 0 | 684 | 0 | 0 |
| `sqrt.approx.ftz.f32` | 0 | 30 | 0 | 133 | 0 | 1 |
| `cvt.f32.f16` | 5 | 5 | 6 | 6 | 1 | 1 |
| `cvt.rn.f16.f32` | 5 | 5 | 14 | 14 | 2 | 2 |
| `setp.gt.ftz.f32` | 0 | 7 | 0 | 181 | 0 | 0 |
| `mul.f16` | 3 | 3 | 10 | 10 | 1 | 1 |
| `lg2.approx.ftz.f32` | 0 | 5 | 0 | 5 | 0 | 1 |
| `neg.ftz.f32` | 0 | 4 | 0 | 66 | 0 | 0 |
| `add.f16` | 1 | 1 | 8 | 8 | 1 | 1 |
| `cvt.rni.f32.f32` | 1 | 1 | 1 | 1 | 1 | 1 |
| `ld.global.b8` | 1 | 1 | 1 | 1 | 0 | 0 |
| `mul.bf16` | 1 | 1 | 1 | 1 | 0 | 0 |
| `mul.f64` | 1 | 1 | 1 | 1 | 0 | 0 |
| `setp.lt.ftz.f32` | 0 | 2 | 0 | 64 | 0 | 0 |
| `cvt.rzi.ftz.s32.f32` | 0 | 1 | 0 | 1 | 0 | 0 |
| `cvt.rzi.s32.f32` | 1 | 0 | 1 | 0 | 0 | 0 |
| `rcp.approx.ftz.f32` | 0 | 1 | 0 | 1 | 0 | 0 |
| `setp.geu.f32` | 1 | 0 | 1 | 0 | 0 | 0 |
| `setp.geu.ftz.f32` | 0 | 1 | 0 | 1 | 0 | 0 |
| `setp.leu.f32` | 1 | 0 | 1 | 0 | 0 | 0 |
| `setp.leu.ftz.f32` | 0 | 1 | 0 | 1 | 0 | 0 |
| `rsqrt.approx.f32` | 0 | 0 | 0 | 0 | 1 | 0 |
| `rsqrt.approx.ftz.f32` | 0 | 0 | 0 | 0 | 0 | 1 |

### CUDA math intrinsics

Call sites count literal CUDA calls outside comments. Each probe compiles a separate one-element kernel with independent pointer inputs. The PTX columns list distinct compute instructions in emission order, omitting parameter, address-conversion and memory traffic. Probes are outside the corpus totals.

| Intrinsic | Sources | Call sites | Default PTX | Fast PTX | First refusal or proof |
|---|---|---|---|---|---|
| `fmaxf` | 43 | 300 | `max.f32` | `max.ftz.f32` | Default `max.f32 (a Max needs the reduction form)`<br>Fast `%entry: unsupported instruction max.ftz.f32 %r3, %r1, %r2` |
| `expf` | 33 | 272 | `fma.rn.f32` `cvt.sat.f32.f32` `mov.b32` `fma.rm.f32` `add.f32` `neg.f32` `shl.b32` `ex2.approx.ftz.f32` `mul.f32` | `mul.ftz.f32` `ex2.approx.ftz.f32` | Default `%entry: unsupported instruction ex2.approx.ftz.f32 %r12, %r10`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r2, %r1, 0f3FB8AA3B` |
| `sqrtf` | 30 | 129 | `sqrt.rn.f32` | `sqrt.approx.ftz.f32` | Default 1 Bend claim<br>Fast `%entry: unsupported instruction sqrt.approx.ftz.f32 %r2, %r1` |
| `logf` | 5 | 5 | `setp.lt.f32` `mul.f32` `selp.f32` `add.s32` `and.b32` `sub.s32` `cvt.rn.f32.s32` `fma.rn.f32` `add.f32` `setp.gt.u32` `setp.eq.f32` | `lg2.approx.ftz.f32` `mul.ftz.f32` | Default `a float comparison`<br>Fast `%entry: unsupported instruction lg2.approx.ftz.f32 %r2, %r1` |
| `__float2half` | 4 | 5 | `cvt.rn.f16.f32` | `cvt.rn.f16.f32` | `%entry: unsupported instruction cvt.rn.f16.f32 %rs1, %r1` |
| `__half2float` | 4 | 4 | `cvt.f32.f16` | `cvt.f32.f16` | `%entry: unsupported instruction cvt.f32.f16 %r1, %rs1` |
| `__bfloat162float` | 3 | 4 | `cvt.f32.bf16` | `cvt.f32.bf16` | `access width in ld.global.b16 %rs1, [%rd4]` |
| `__hmul` | 3 | 3 | `mul.f16` | `mul.f16` | `%entry: unsupported instruction mul.f16 %rs1,%rs2,%rs3` |
| `__float2bfloat16` | 2 | 2 | `cvt.rn.bf16.f32` | `cvt.rn.bf16.f32` | `cvt.bf16.f32` |
| `__float2bfloat16_rn` | 1 | 1 | `cvt.rn.bf16.f32` | `cvt.rn.bf16.f32` | `cvt.bf16.f32` |
| `__float2half_rn` | 1 | 1 | `cvt.rn.f16.f32` | `cvt.rn.f16.f32` | `%entry: unsupported instruction cvt.rn.f16.f32 %rs1, %r1` |
| `__hadd` | 1 | 1 | `add.f16` | `add.f16` | `%entry: unsupported instruction add.f16 %rs1,%rs2,%rs3` |
| `rintf` | 1 | 1 | `cvt.rni.f32.f32` | `cvt.rni.f32.f32` | `%entry: unsupported instruction cvt.rni.f32.f32 %r2, %r1` |
| `rsqrtf` | 0 | 0 | `rsqrt.approx.f32` | `rsqrt.approx.ftz.f32` | Default `%entry: unsupported instruction rsqrt.approx.f32 %r2, %r1`<br>Fast `%entry: unsupported instruction rsqrt.approx.ftz.f32 %r2, %r1` |

## Source scorecard

A dash marks a stage that did not run. The CPU column records one complete concrete launch and reference comparison for the selected replay cases. The Bend column requires every store verification condition to return a derived claim. First refusals are shown in execution order for the proof pipeline, with separate CPU diagnostics when they differ.

### Shipped candidate/spec pairs

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `examples/.lemma/arrive-b67d714d63a6/candidate.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `shl.b32 on a float or predicate`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r6, %r5, 0f41400000` |
| `examples/.lemma/arrive-ff0e41a9200d/candidate.cu` | 1 | pass | pass | pass | pass | fail | `mul.s32 on a float or predicate` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | 9 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | 8 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | 10 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | 9 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/decode_at-442d9d51a52c/candidate.cu` | 1 | pass | pass | fail | — | — | Default `$L__BB0_28: unsupported instruction ex2.approx.ftz.f32 %r371, %r369`<br>Fast `%after7: unsupported instruction fma.rn.ftz.f32 %r112, %r111, %r111, 0f00000000` |
| `examples/.lemma/embed-3572cf96a917/candidate.cu` | 1 | pass | pass | pass | pass | fail | `negative immediate in a natural-number certificate` |
| `examples/.lemma/embed-361c90cce049/candidate.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `shl.b32 on a float or predicate`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r15, %r14, 0f41400000` |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | 3 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | 4 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/gated-58836fb00129/candidate.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5gatedPfPKfS1_S1_i_param_4 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction fma.rn.ftz.f32 %r9, %r61, %r7, %r8` |
| `examples/.lemma/lif-2f31af185510/candidate.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z3lifPfPKfS1_i_param_3 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction add.ftz.f32 %r7, %r95, 0fBF800000` |
| `examples/.lemma/logits-13ec27d565d7/candidate.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/logits-1b1b12e3d439/candidate.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/logits-3195ab56515f/candidate.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/logits-697c4fe88c89/candidate.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/.lemma/replay-d8be962d093e/candidate.cu` | 1 | pass | pass | fail | — | — | Default `$L__BB0_20: unsupported instruction ex2.approx.ftz.f32 %r353, %r351`<br>Fast `$L__BB0_2: unsupported instruction fma.rn.ftz.f32 %r63, %r62, %r62, 0f00000000` |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | 4 | pass | fail | — | — | — | `expected one supported .entry` |

### Other tracked CUDA files

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `examples/attention_10k/attend.cu` | 1 | pass | pass | fail | — | — | Default `$L__BB0_3: unsupported instruction ex2.approx.ftz.f32 %r463, %r461`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r66, %r1, %r65, 0f00000000` |
| `examples/proposals/codex/attention_pool.cu` | 1 | pass | pass | fail | — | — | Default `%entry: unsupported instruction ex2.approx.ftz.f32 %r40, %r38`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r5, %r3, %r4, 0f00000000` |
| `examples/proposals/codex/image_resnet.cu` | 5 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/codex/linear_readout.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `store_0: unsupported: the spec reads t0 before it is defined in store_0`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r5, %r3, %r4, 0f00000000` |
| `examples/proposals/codex/mnist_mlp.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/codex/residual_mlp.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `-7*(9363*tx // 65536) + tx may leave the u16 range [-14, 20]`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r6, %r3, %r5, 0f00000000` |
| `examples/proposals/codex/temporal_conv.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `-20*(205*(tx // 4) // 1024) + 4*(tx // 4) may leave the u16 range [-20, 36]`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r14, %r12, %r13` |
| `examples/proposals/codex/transformer_encoder.cu` | 7 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/fused/attention_pool.cu` | 1 | pass | pass | fail | — | — | Default `%after2: unsupported instruction ex2.approx.ftz.f32 %r40, %r38`<br>Fast `%after0: unsupported instruction fma.rn.ftz.f32 %r7, %r5, %r6, 0f00000000` |
| `examples/proposals/fused/image_resnet.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `-14*((18725*(tx // 2) // 65536) // 2) + tx may leave the u16 range [-1022, 1023]`<br>Fast `$L__BB0_1: unsupported instruction fma.rn.ftz.f32 %r20, %r17, %r19, 0f00000000` |
| `examples/proposals/fused/lenet_mnist.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `a load of _ZZ11lenet_mnistPfPKfS1_S1_S1_S1_S1_S1_S1_S1_S1_S1_E2h4 in phase 4, for which no invariant says what it holds`<br>Fast `$L__BB0_2: unsupported instruction fma.rn.ftz.f32 %r39, %r38, %r5, 0f00000000` |
| `examples/proposals/fused/linear_readout.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `store_0: unsupported: the spec reads t0 before it is defined in store_0`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r5, %r3, %r4, 0f00000000` |
| `examples/proposals/fused/mnist_mlp.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `cycle at $L__BB0_1 without a cutpoint invariant`<br>Fast `$L__BB0_1: unsupported instruction fma.rn.ftz.f32 %r4, %r2, %r3, %r103` |
| `examples/proposals/fused/residual_mlp.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `a load of _ZZ12residual_mlpPfPKfS1_S1_S1_E3hid in phase 1, for which no invariant says what it holds`<br>Fast `%after0: unsupported instruction fma.rn.ftz.f32 %r9, %r7, %r8, %r4` |
| `examples/proposals/fused/temporal_conv.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `-20*(205*(tx // 4) // 1024) + 4*(tx // 4) may leave the u16 range [-20, 36]`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r14, %r12, %r13` |
| `examples/proposals/fused/transformer_encoder.cu` | 7 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/historical/image_resnet.cu` | 7 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/historical/lenet_mnist.cu` | 7 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/historical/mnist_mlp.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/historical/transformer_encoder.cu` | 22 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/kv_cache/decode_at_8.cu` | 5 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/kv_cache/replay_2.cu` | 5 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/kv_cache/replay_5.cu` | 5 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/kv_cache/replay_8.cu` | 5 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/kv_cache/replay_n.cu` | 5 | pass | fail | — | — | — | `expected one supported .entry` |
| `examples/proposals/recurrence/cumsum_astra.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_4: unsupported instruction add.ftz.f32 %r39, %r221, %r38` |
| `examples/proposals/recurrence/cumsum_n.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `by-value parameter _Z6cumsumPfPKfi_param_2 = 7 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction add.ftz.f32 %r8, %r68, %r7` |
| `examples/proposals/recurrence/gated_wide.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5gatedPfPKfS1_S1_i_param_4 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction fma.rn.ftz.f32 %r9, %r61, %r7, %r8` |
| `examples/proposals/recurrence/lif_wide.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z3lifPfPKfS1_i_param_3 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction add.ftz.f32 %r7, %r95, 0fBF800000` |
| `examples/proposals/recurrence/smooth_n.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `by-value parameter _Z6smoothPfPKfS1_i_param_3 = 9 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction fma.rn.ftz.f32 %r8, %r70, 0f3F000000, %r7` |
| `examples/proposals/transformer_replay_3.cu` | 16 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/false_negatives/astra_cumsum/call13.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_4: unsupported instruction add.ftz.f32 %r48, %r443, %r47` |
| `tests/false_negatives/astra_cumsum/call14.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_4: unsupported instruction add.ftz.f32 %r34, %r262, %r33` |
| `tests/false_negatives/astra_cumsum/call16.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction add.ftz.f32 %r23, %r230, %r22` |
| `tests/false_negatives/astra_cumsum/call19.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_4: unsupported instruction add.ftz.f32 %r31, %r329, %r30` |
| `tests/false_negatives/astra_cumsum/call23.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_4: unsupported instruction add.ftz.f32 %r32, %r342, %r31` |
| `tests/false_negatives/astra_cumsum/call5.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction add.ftz.f32 %r20, %r201, %r19` |
| `tests/false_negatives/astra_cumsum/call6.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/false_negatives/astra_cumsum/call9.cu` | 1 | pass | pass | pass / fail | — | fail / — | Default `by-value parameter _Z5cumulPfPKfi_param_2 = 1024 requires a scalar VC binding`<br>Fast `$L__BB0_3: unsupported instruction add.ftz.f32 %r39, %r410, %r38` |

### Saved CUDA tests

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `tests/cuda/0153e78fb7bb36a3.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/079cd9d56f35bc13.cu` | 27 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/0932fc3541b56dd8.cu` | 24 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/0bcfe229e9fe5b32.cu` | 13 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/0fd0ee79ce32d217.cu` | 528 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/10782fc6aef5ccbc.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/12394ba19c3b4ca6.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/13bf9cab1f91a9af.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/1e7869b4d54314eb.cu` | 9 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/2eb76c32b953c1dd.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/302d5713471e2ec2.cu` | 4 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/335e05dc84e9e6d9.cu` | 1696 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/346b61b8af2c6fcf.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `negative immediate in a natural-number certificate`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r25, %r23, %r24` |
| `tests/cuda/3ae1295d7b74010c.cu` | 4 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/3b68c15d4b68e02d.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/3d36382bcdaa9557.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/3f3e6af88687ed3a.cu` | 3 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/3ffb31ef8ce4ac63.cu` | 1 | pass | pass | pass | pass | fail | `add.s32 on a float or predicate` |
| `tests/cuda/46c2d5ccee3b52bd.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/48e26f2cfa92b89a.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/49f7a5ef9ac954f8.cu` | 30 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/4f0b5b3abf382e7c.cu` | 12 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/59b377aab1a41628.cu` | 21 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/5bc9e448f24b0296.cu` | 1 | pass | pass | pass | pass | fail | `condition tx depends on more than []` |
| `tests/cuda/5db5424388755937.cu` | 10 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/5f16ed5e0f88139f.cu` | 3 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/600a5fd7e60c20bb.cu` | 124 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/61c01950f02cddfe.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/66bdfc0808df8926.cu` | 15 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/67229c50ced98c53.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/69be5a58d7437711.cu` | 123 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/6a2484b3b4933889.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `negative immediate in a natural-number certificate`<br>Fast `%after0: unsupported instruction fma.rn.ftz.f32 %r27, %r25, %r26, 0f00000000` |
| `tests/cuda/6a74125190a2ed20.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/706fde1bccc7594d.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/76ca647b1d3ba206.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `a float comparison`<br>Fast `%after0: unsupported instruction setp.gt.ftz.f32 %p2, %r10, 0f00000000` |
| `tests/cuda/7871d736a9723d5f.cu` | 4 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/7ee9be3f7fe49331.cu` | 6 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/8220e2ce2df1ceec.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/929418c2a15ccdf5.cu` | 6 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/92efbecc18589ee7.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/962df05d4bb45fcb.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/962f5a56d247f30e.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/9d9bd213517abc60.cu` | 3 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/a9a5456e6e9987b0.cu` | 12 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/b0e5788109f15ce5.cu` | 101 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/c3645c73f2af05a7.cu` | 18 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/c69d26eda33c95d6.cu` | 528 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/c87bc786c2d3d6ee.cu` | 6 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/cc35b8ced3323db3.cu` | 4 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/d0319c2411d9f165.cu` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/d15e2d4371dcfb10.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/d85685c70dc0c762.cu` | 9 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/eb919197c25374ef.cu` | 123 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/ed8adc930df8048a.cu` | 6 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/f234f65728da0eb2.cu` | 124 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/f963415692c769d9.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |
| `tests/cuda/f967b821adb7f585.cu` | 31 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/cuda/fa1330b112195b32.cu` | 1 | pass | pass | pass | pass | fail | `negative immediate in a natural-number certificate` |
| `tests/cuda/fdd9c204074f17c0.cu` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction add.ftz.f32 %r7, %r6, 0f00000000` |

### Inline tests

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `tests/test_float4.py::DOT` | 1 | pass | pass | pass / fail | fail / — | fail / — | Default `vector access in ld.global.v4.b32 {%r5, %r6, %r7, %r8}, [%rd7]`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r13, %r6, %r10` |
| `tests/test_float4.py::SCALAR` | 1 | pass | pass | pass / fail | pass / — | pass / — | Default 1 Bend claim<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r9, %r7, %r8` |
| `tests/test_dtypes.py::HALF_DOT` | 1 | pass | pass | fail | — | — | `%entry: unsupported instruction cvt.rn.f16.f32 %rs4, %r1` |
| `tests/test_dtypes.py::LOOKUP[signed char]` | 1 | pass | pass | pass | fail | fail | `access width in ld.global.s8 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[unsigned char]` | 1 | pass | pass | fail | — | — | `%entry: unsupported operands ld.global.b8 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[short]` | 1 | pass | pass | pass | fail | fail | `access width in ld.global.b16 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[unsigned short]` | 1 | pass | pass | pass | fail | fail | `access width in ld.global.b16 %rs1, [%rd8]` |
| `tests/test_dtypes.py::LOOKUP[int]` | 1 | pass | pass | pass | pass | fail | `shl.b32 on a float or predicate` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[0]` | 1 | pass | pass | pass / fail | pass / — | pass / — | Default 1 Bend claim<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r3, %r2, 0f3F000000` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[1]` | 1 | pass | pass | fail | — | — | `%entry: unsupported instruction cvt.rn.f16.f32 %rs3, %r1` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[2]` | 1 | pass | pass | fail | — | — | `%entry: unsupported instruction cvt.rn.f16.f32 %rs1, %r1` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[3]` | 1 | pass | pass | pass / fail | fail / — | fail / — | Default `cvt.bf16.f32`<br>CPU `bf16 conversion in the concrete runner`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r6, %r2, %r4` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[4]` | 1 | pass | pass | pass / fail | fail / — | fail / — | Default `access width in ld.global.b16 %rs1, [%rd6]`<br>Fast `%entry: unsupported instruction mul.ftz.f32 %r3, %r1, 0f3F000000` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[5]` | 1 | pass | pass | fail | — | — | `%entry: unsupported instruction mul.f64 %rd8, %rd7, 0d3FE0000000000000` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[6]` | 1 | pass | pass | fail | — | — | `%entry: unsupported instruction cvt.f32.f16 %r1, %rs1` |
| `tests/test_dtypes.py::test_conversions_between_floating_types_are_the_identity[7]` | 1 | pass | pass | fail | — | — | `%entry: unsupported instruction cvt.rn.f16.f32 %rs1, %r1` |
| `tests/test_dtypes.py::test_the_older_cuda_form_reads_every_floating_type_as_reals[0]` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `condition tx depends on more than []`<br>Fast `%after0: unsupported instruction mul.ftz.f32 %r6, %r5, 0f3F000000` |
| `tests/test_dtypes.py::test_the_older_cuda_form_reads_every_floating_type_as_reals[1]` | 1 | pass | pass | fail | — | — | `%after0: unsupported instruction cvt.f32.f16 %r5, %rs1` |
| `tests/test_dtypes.py::test_the_older_cuda_form_reads_every_floating_type_as_reals[2]` | 1 | pass | pass | fail | — | — | `%after0: unsupported instruction mul.bf16 %rs3,%rs1,%rs2` |
| `tests/test_kernels.py::MATVEC` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `cycle at $L__BB0_1 without a cutpoint invariant`<br>Fast `$L__BB0_1: unsupported instruction fma.rn.ftz.f32 %r4, %r2, %r3, %r50` |
| `tests/test_kernels.py::TILED` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `a load of _ZZ2mmPfPKfS1_E1a in phase 1, for which no invariant says what it holds`<br>Fast `$L__BB0_2: unsupported instruction fma.rn.ftz.f32 %r28, %r24, %r27, 0f00000000` |
| `tests/test_kernels.py::TILED_2D` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `or of [(tx % 4) + 8*(tx // 4), 4*(bx % 2)] that is not an addition`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r28, %r24, %r27, 0f00000000` |
| `tests/test_kernels.py::TWO_COLUMNS` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `store_1: bend rejected the proof of eq_store_1`<br>Fast `%entry: unsupported instruction fma.rn.ftz.f32 %r7, %r5, %r6, 0f00000000` |
| `tests/test_kernels.py::REGISTERS` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `a load of _ZZ2mmPfPKfS1_E2zs in phase 1, for which no invariant says what it holds`<br>Fast `$L__BB0_6: unsupported instruction fma.rn.ftz.f32 %r40, %r36, %r38, %r70` |
| `tests/test_kernels.py::PARTS` | 2 | pass | fail | — | — | — | `expected one supported .entry` |
| `tests/test_kernels.py::PADDED` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `a load of _ZZ2mmPfPKfS1_E2zs in phase 1, for which no invariant says what it holds`<br>Fast `$L__BB0_6: unsupported instruction fma.rn.ftz.f32 %r38, %r34, %r36, %r67` |
| `tests/test_kernels.py::WIDE` | 1 | pass | pass | pass / fail | pass / — | fail / — | Default `negative immediate in a natural-number certificate`<br>Fast `%entry: unsupported instruction add.ftz.f32 %r11, %r10, 0f3F800000` |
| `tests/test_kernels.py::SIZED[n=5]` | 2 | pass | fail | — | — | — | `expected one supported .entry` |

### Runtime

| Source | Entries | Compile | Parse | Lower | CPU | Bend | First refusal or proof |
|---|---|---|---|---|---|---|---|
| `lemma/gpu.py::_AS_INDEX` | 1 | pass | pass | fail | — | — | Default `%after0: unsupported instruction setp.leu.f32 %p2, %r2, 0f00000000`<br>Fast `%after0: unsupported instruction setp.leu.ftz.f32 %p2, %r2, 0f00000000` |

### Entry-level instruction diagnostics

All listed entries inherit their source's module verdict. Each cell below gives the first instruction refusal observed inside that entry, or `decoded` if every local instruction form lowered. Use `--entries` for the listing across the full corpus.

<details><summary>Entry names and first instruction refusals</summary>

| Source | CUDA entry | Default | Fast |
|---|---|---|---|
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `norm1` | decoded | `unsupported instruction fma.rn.ftz.f32 %r7, %r6, %r6, 0f00000000` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `project` | decoded | `unsupported instruction fma.rn.ftz.f32 %r35, %r4, %r34, 0f00000000` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `rotate` | decoded | `unsupported instruction mul.ftz.f32 %r21, %r16, %r20` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `attend` | `unsupported instruction ex2.approx.ftz.f32 %r130, %r128` | `unsupported instruction fma.rn.ftz.f32 %r21, %r19, %r20, %r177` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `mix` | decoded | `unsupported instruction fma.rn.ftz.f32 %r33, %r31, %r32, 0f00000000` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `attention_out` | decoded | `unsupported instruction fma.rn.ftz.f32 %r17, %r3, %r16, 0f00000000` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `norm2` | decoded | `unsupported instruction fma.rn.ftz.f32 %r7, %r6, %r6, 0f00000000` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `route` | decoded | `unsupported instruction fma.rn.ftz.f32 %r11, %r6, %r10, 0f00000000` |
| `examples/.lemma/attend-348c940e9d9b/candidate.cu` | `choose` | decoded | `unsupported instruction setp.gt.ftz.f32 %p1, %r6, %r4` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `norm1` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `project` | decoded | `unsupported instruction fma.rn.ftz.f32 %r38, %r37, %r4, 0f00000000` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `write_cache` | decoded | `unsupported instruction sub.ftz.f32 %r14, %r13, %r5` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `attend` | `unsupported instruction ex2.approx.ftz.f32 %r328, %r326` | `unsupported instruction fma.rn.ftz.f32 %r11, %r9, %r10, %r381` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `mix` | decoded | `unsupported instruction fma.rn.ftz.f32 %r16, %r14, %r15, 0f00000000` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `attention_out` | decoded | `unsupported instruction fma.rn.ftz.f32 %r7, %r5, %r6, 0f00000000` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `route` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/attend_decode-0dbb914bad07/candidate.cu` | `choose` | decoded | `unsupported instruction setp.gt.ftz.f32 %p1, %r4, %r2` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `norm1` | decoded | `unsupported instruction fma.rn.ftz.f32 %r6, %r5, %r5, 0f00000000` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `project` | decoded | `unsupported instruction fma.rn.ftz.f32 %r32, %r31, %r4, 0f00000000` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `rotate` | decoded | `unsupported instruction mul.ftz.f32 %r23, %r18, %r22` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `attend` | `unsupported instruction ex2.approx.ftz.f32 %r128, %r126` | `unsupported instruction fma.rn.ftz.f32 %r19, %r17, %r18, %r175` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `mix` | decoded | `unsupported instruction fma.rn.ftz.f32 %r36, %r34, %r35, 0f00000000` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `attention_out` | decoded | `unsupported instruction fma.rn.ftz.f32 %r15, %r3, %r14, 0f00000000` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `norm2` | decoded | `unsupported instruction fma.rn.ftz.f32 %r6, %r5, %r5, 0f00000000` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `hidden` | `unsupported instruction ex2.approx.ftz.f32 %r457, %r455` | `unsupported instruction mul.ftz.f32 %r21, %r14, %r18` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `down_parts` | decoded | `unsupported instruction fma.rn.ftz.f32 %r67, %r65, %r62, %r104` |
| `examples/.lemma/block-e4cda715085f/candidate.cu` | `down` | decoded | `unsupported instruction add.ftz.f32 %r6, %r5, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `norm1` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `project` | decoded | `unsupported instruction fma.rn.ftz.f32 %r33, %r4, %r32, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `write_cache` | decoded | `unsupported instruction sub.ftz.f32 %r14, %r13, %r5` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `attend` | `unsupported instruction ex2.approx.ftz.f32 %r329, %r327` | `unsupported instruction fma.rn.ftz.f32 %r12, %r10, %r11, %r381` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `mix` | decoded | `unsupported instruction fma.rn.ftz.f32 %r17, %r15, %r16, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `attention_out` | decoded | `unsupported instruction fma.rn.ftz.f32 %r6, %r4, %r5, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `norm2` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `hidden` | `unsupported instruction ex2.approx.ftz.f32 %r287, %r285` | `unsupported instruction fma.rn.ftz.f32 %r6, %r4, %r5, 0f00000000` |
| `examples/.lemma/decode-58c47f2e7407/candidate.cu` | `down` | decoded | `unsupported instruction fma.rn.ftz.f32 %r5, %r3, %r4, %r208` |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | `hidden` | `unsupported instruction ex2.approx.ftz.f32 %r190, %r188` | `unsupported instruction fma.rn.ftz.f32 %r11, %r9, %r10, %r188` |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | `weigh` | `unsupported instruction ex2.approx.ftz.f32 %r36, %r34` | `unsupported instruction max.ftz.f32 %r9, %r8, %r8` |
| `examples/.lemma/experts-b59703eded86/candidate.cu` | `mixture` | decoded | `unsupported instruction fma.rn.ftz.f32 %r14, %r12, %r13, 0f00000000` |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `hidden` | `unsupported instruction ex2.approx.ftz.f32 %r462, %r460` | `unsupported instruction mul.ftz.f32 %r26, %r19, %r23` |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `weigh` | `unsupported instruction ex2.approx.ftz.f32 %r41, %r39` | `unsupported instruction max.ftz.f32 %r14, %r13, %r13` |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `widen_parts` | decoded | `unsupported instruction fma.rn.ftz.f32 %r157, %r136, %r129, %r157` |
| `examples/.lemma/experts-cf23027df4a9/candidate.cu` | `mixture` | decoded | `unsupported instruction add.ftz.f32 %r15, %r14, 0f00000000` |
| `examples/.lemma/logits-13ec27d565d7/candidate.cu` | `final_norm` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/logits-13ec27d565d7/candidate.cu` | `unembed` | decoded | `unsupported instruction fma.rn.ftz.f32 %r7, %r5, %r6, 0f00000000` |
| `examples/.lemma/logits-1b1b12e3d439/candidate.cu` | `final_norm` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/logits-1b1b12e3d439/candidate.cu` | `unembed` | decoded | `unsupported instruction fma.rn.ftz.f32 %r6, %r4, %r5, 0f00000000` |
| `examples/.lemma/logits-3195ab56515f/candidate.cu` | `final_norm` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/logits-3195ab56515f/candidate.cu` | `unembed` | decoded | `unsupported instruction fma.rn.ftz.f32 %r7, %r5, %r6, 0f00000000` |
| `examples/.lemma/logits-697c4fe88c89/candidate.cu` | `final_norm` | decoded | `unsupported instruction fma.rn.ftz.f32 %r4, %r3, %r3, 0f00000000` |
| `examples/.lemma/logits-697c4fe88c89/candidate.cu` | `unembed` | decoded | `unsupported instruction fma.rn.ftz.f32 %r6, %r4, %r5, 0f00000000` |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `hidden_partials` | decoded | `unsupported instruction fma.rn.ftz.f32 %r25, %r23, %r24, 0f00000000` |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `network_step` | `unsupported instruction ex2.approx.ftz.f32 %r166, %r164` | `unsupported instruction add.ftz.f32 %r9, %r8, 0f00000000` |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `update_moments` | decoded | `unsupported instruction fma.rn.ftz.f32 %r13, %r11, %r12, 0f00000000` |
| `examples/.lemma/step-df5c20d80fdb/candidate.cu` | `update_parameters` | decoded | `unsupported instruction sub.ftz.f32 %r2, %r8, %r7` |

</details>

<!-- end measurements -->

## Checklist for retiring the CUDA readers

1. [ ] **Read and compose complete modules.** Preserve module-scope declarations, each entry's symbol and parameter layout, shared allocations, device functions and calls. Bind the ordered launch plan, intermediate buffer lifetimes and in-place updates. Use the four-entry training step and the two-launch `PARTS` and `SIZED` tests as acceptance cases. A module pass should include every launch needed for the final outputs. [Reader](ptx.py) · [Current launch plan](../../lemma/kernels.py)
2. [ ] **Prove the launch bounds and integer memory model.** Bind by-value sizes to named spec dimensions. Carry lane predicates through tail returns, model bounded index loads, and prove signed narrowing, masks and constant-division rewrites over the path's actual range. The default first refusals include 19 thread-dependent guards and 14 scalar parameter bindings. Check the legacy six-element reduction in its actual 256-thread block, both embedding shapes, and the same recurrence CUDA at multiple values of `n`. [Integer domain](symbolic.py) · [Bit certificates](bitproof.py)
3. [ ] **Generate and check loop and shared-memory invariants.** Provide loop heads, trip counts, carried registers, and per-barrier tile contents from a checked proposal. Prove convergence, memory bounds, unique writers and complete output coverage, including guarded stores. Exercise the MATVEC backedge, padded and register-tiled products, and the Astra cumulative sums. Derive a reusable tensor program with intermediate definitions in scope for the store proof. Both linear-readout proposals currently match numerically and stop on the missing definition of `t0` in the store claim. [VCs](vc.py) · [Tiled tests](../../tests/test_kernels.py) · [Cumulative-sum regressions](../../tests/false_negatives/test_astra_cumsum.py)
4. [ ] **Give math instructions a checked interpretation for each compiler mode.** Default `expf` already contains a flush-to-zero approximate exponential in all 33 sources that call it. Fast math adds refusals for common arithmetic, including `add.ftz.f32` in 106 sources. Model float predicates, rounding modes, saturation and libdevice sequences, and state the relationship between approximate operations and the spec. The default `sqrtf` probe proves a real square root. Fast `sqrtf` and both `rsqrtf` probes currently stop in lowering. Check the intrinsic probes and the compiled attention/softmax modules under both flags. [Lowerer](lower_ptx.py) · [Operation domains](uop.py)
5. [ ] **Preserve tensor element and vector semantics.** Connect scalar and vector widths to the actual buffer element type, alignment and bounds. Cover byte and halfword indices, float4, fp16, bf16 and fp64 arithmetic and conversions. Compare the scalar and vector dot products against the same spec, retain refusals for type punning and for unsupported device allocations, and rerun the stem and MMA mutation suites. [Float4 tests](../../tests/test_float4.py) · [Dtype tests](../../tests/test_dtypes.py) · [Stem](STEM_REPORT.md) · [MMA convolution](CONV3X3_REPORT.md)
6. [ ] **Wire the proved artifact into admission and execution.** Return the candidate `Program`, launch plan, certificate and claim from the PTX route. Bind cache entries to the compiled artifact, target, flags, launch ABI and spec. Load the checked PTX in `GpuProgram` and test both the parameter-block and CuPy launch paths. Replace the two source-reader dispatches in verification and the agent workspace, and migrate the launch/size metadata, legacy signatures, element types, reserved names, shared exception types and availability checks. Run strict admission, CPU/GPU output, cache replay and negative/mutation tests before removing `clang.py`, `cuda.py`, `libclang_tree.py` and the libclang dependency. [Admission](../../lemma/verify.py) · [Agent checks](../../lemma/agent_workspace.py) · [GPU launcher](../../lemma/gpu.py) · [Package dependencies](../../pyproject.toml)

The 26 tracked CUDA files under `prototypes/ptx_cfg/` are development fixtures for the PTX experiments, including deliberately incorrect kernels. The unified prototype has its own verification suite. All ten requested scripts passed. The six-CTA stem run checked 124,684 closed word equations, all 2,916 stencil coordinates and both traced outputs in Bend. The two-CTA convolution checked both residual modes under its bf16 MMA contract. These fixed-launch results use their existing proof evidence and are outside the 146-source denominator. [Stem verification](STEM_REPORT.md) · [Convolution verification](CONV3X3_REPORT.md)
