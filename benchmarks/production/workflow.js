export const meta = {
  name: 'lemma-production-lean',
  description: 'Lean run for issue #52: drive target kernels to PROVED one at a time (trusted-reader changes with soundness test pairs), one combined red-team and audit review each, then fixes',
  phases: [
    { title: 'Close', detail: 'drive one target kernel to PROVED (Sonnet, escalating if stuck)', model: 'sonnet' },
    { title: 'Review', detail: 'red team and audit of the commit: the soundness gate' },
    { title: 'Fix', detail: 'fix findings or fail closed' },
  ],
}

// Orchestration of the production benchmark work (Fortuna-laboratories/lemma#52), for Claude Code's
// Workflow tool. One target kernel at a time: an agent drives it to PROVED (reader, lifter and prover
// changes with their soundness test pairs), a second agent red-teams and audits the commits, a third
// fixes what the review found or makes the reader refuse again. Reviews read from the last reviewed
// commit, so no commit between two targets escapes one.
//
// To continue: add finished kernels to DONE, set `lastHead` to the last reviewed commit, list in `open`
// the review findings that are still open, and run it with
//   Workflow({scriptPath: ".../benchmarks/production/workflow.js",
//             args: {scratch: "<a directory outside the repository>", trailers: ["<commit trailer>", ...]}})

const A = {"scratch": "/tmp/lemma-production-scratch", "m0brief": "Write benchmarks/production/mutate.py (development tooling, not part of the lemma package, no change under lemma/). Given a kernel directory name, it produces one-token mutants of kernel.cu, keeps those real NVRTC accepts (import nvrtc_check from the same directory), runs \"python -m lemma verify\" on each exactly as run.py does (same spec, same --kernel, a timeout), and reports each mutant as killed (refused, undecided, timeout) or SURVIVED (proved), with a final kill rate and exit code 1 if any survived. Mutants, deterministic and reproducible (no randomness; an optional --limit N picks evenly spaced ones): arithmetic operator swaps (+ - * /), relational flips (< <= > >=, == !=), integer literal plus or minus one, float literal changes, swapping two adjacent call arguments or two index terms, deleting a __syncthreads() or a store statement, replacing a shuffle offset, threadIdx with blockIdx, .x with .y of a vector lane. Mutate only inside function bodies, never inside comments or \"// lemma:\" lines, using a small C tokenizer (not regex over raw text). Also read an optional benchmarks/production/<name>/mutants.json: a list of {\"id\", \"find\", \"replace\", \"why\"} curated mutants, where \"find\" must occur exactly once in kernel.cu; apply them the same way. If the unmutated kernel is not proved, say so and exit 2: a kill rate then means nothing. Options: --json out.json, --timeout, --limit, --only-curated, --keep DIR (write the mutant files). Test it on a kernel that proves today: build a small directory under tests/ or use a temporary directory in a test, with a simple proved kernel (see tests/false_negatives and tests/test_reader_soundness.py for texts that prove), and check that it reports mutants as killed and that an equivalent mutant (for example a*b to b*a is not generated, but x+0.0f style no-ops if you add them) is reported as survived. Add tests/test_production_mutate.py. Document usage at the top of the file and in a short section of benchmarks/production/PORTING.md or README.", "targets": [{"kernel": "vllm-silu-and-mul", "notes": "The wave 1 target. Earlier scouting found it needs: float2/int4/int64 in the prelude, __ldg read as a load, a value struct scalarised, a 16-byte vector store (several stores into one output), a float4-style load through a local pointer, and in the prover a rule for per-lane Select chains plus the constant simplifications of PLAN.md item P1 (x*1, x+0). The port's own scaffolding may still need its NVRTC clean-up (see the [port:vllm-silu-and-mul] commit). This is the first kernel through: it needs the front-end floor of PLAN.md wave 1 (items I1 to I6 and P1), but implement only what this kernel and the general rule need, each construct read for what it means in general or refused. Budget your effort: the floor is large, so land it in a few coherent commits (lexical screen, prelude and integer types, declarations and aggregates, pointers, vector moves, prover), each with its soundness test pairs."}, {"kernel": "torch-depthwise", "notes": "PLAN.md wave 2: items I7 (loop and thread-split generalisation), I8-lite (index subexpressions that fold, such as x - (x/w)*w), the accessor struct of I4, and the constant-bound sum expansion of P1. Padding 0 at the spec's shapes."}, {"kernel": "vllm-rotary", "notes": "PLAN.md wave 3: item I9 (in-place elementwise update where each element is read and then written by the thread that owns it, and several stores whose index sets partition one output, disjointness and coverage proved), a lane split inside an inlined call, int64 positions, a gather through a loaded index, and the claim matching the spec's select/cat against two stores."}, {"kernel": "openfold-softmax", "notes": "PLAN.md wave 4: I7 ragged per-lane loops, I9 in-place update, I12 warp shuffles (read as the other lane's value by substituting its position; refuse when the source lane may have returned or diverged, or on a mask or width mismatch), I14 minus infinity only as the identity of max, and the Tier 1 reduction-tree rules of P2."}, {"kernel": "torch-softmax", "notes": "PLAN.md wave 4: I10 launch geometry (dim3 grid and block; refuse any use of .y or .z the launch line does not state), I7 with break and halving counters, I12 shuffles, I14 padding with minus infinity and the float-equality guard, functors and 2-D thread-local arrays, P2."}, {"kernel": "vllm-rmsnorm", "notes": "PLAN.md wave 4: I11 alignment dispatch (address bit tests fold because every buffer base is aligned: make the launcher guarantee and assert what the reading needs), I13 CUB BlockReduce as a trusted model keyed on the real library call (lane 0 gets the reduction over the first num_valid lanes) and the lane-0 shared broadcast after a barrier, lambdas passed to a function template (libclang does not walk instantiated bodies: find a sound way or report blocked), P1 and P2."}, {"kernel": "d01_fused_adamw", "notes": "PLAN.md wave 4: struct metadata folded per block (I4), in-place updates of several outputs (I9), the alignment check (I11), double literals cast to float (I15), and the fma, lerp and pow algebra of P3 in the prover. It may need C++17 (structured bindings): if so report it rather than switching dialect silently."}], "side": [{"kind": "m0b"}, {"kind": "port", "name": "torch-softmax"}, {"kind": "port", "name": "vllm-rmsnorm"}, {"kind": "port", "name": "d01_fused_adamw"}]}
// Run arguments (the Workflow tool's `args`): { scratch, branch, trailers }. `scratch` is a directory
// outside the repository for attack files and patches; `trailers` are the lines every commit ends with.
const ARGS = (typeof args !== 'undefined' && args) || {}
const SCRATCH = ARGS.scratch || A.scratch
const BRANCH = ARGS.branch || 'claude/clever-fermi-wop2o6'
const TRAILERS = ARGS.trailers || []

const COMMON = [
  'You are one of several agents improving the Lemma verifier. Repository: /home/user/lemma, branch ' + BRANCH + '. Tracking issue: Fortuna-laboratories/lemma#52.',
  '',
  'WHAT LEMMA IS. A Python function (the spec) and a CUDA text (the candidate) are proved equal over the reals. clang reads the CUDA (lemma/clang.py, lemma/libclang_tree.py), a symbolic executor lifts it to tensor equations (lemma/kernels.py, lemma/ipoly.py), and a prover searches for a proof that Bend checks (lemma/prove.py is the claim; lemma/autoprove.py, algebra.py, normal.py, sumproof.py, recur.py, glue.py and lemma/bend/Lemmas.bend are the untrusted search). The module docstrings of lemma/clang.py and lemma/kernels.py are the specification of the trusted reader. Read them, and CONTRIBUTING.md and docs/verification-boundaries.md, before you touch or judge the reader.',
  '',
  'THE GOAL. benchmarks/production/ holds 57 production CUDA kernels, each with a Lemma spec (spec.py), the flattened kernel (kernel.cu), meta.json and NOTES.md. "python benchmarks/production/run.py [names]" runs "lemma verify" on each and compiles each kernel.cu with real NVRTC. Today none is proved: all are refused by the front end. The ordered work plan is benchmarks/production/PLAN.md (items I1.., P1.., the soundness risks and minimum mutation tests of each, per-kernel critical paths). benchmarks/production/PORTING.md says what a port is, and it overrides PLAN.md where the two differ (in particular: no host headers such as <cstdint>; ports use typedefs, <cuda/std/...>, and the real CUB and cooperative-groups headers). The reader design, once written, is docs/production-reader-design.md.',
  '',
  'RULES, in order of priority.',
  '1. NO FALSE POSITIVES. Lemma must never report PROVED for a text that, compiled by NVRTC and run on a GPU, computes something other than the spec, for any input the spec admits. Everything else yields to this. When a construct cannot be read exactly right in every case, the reader refuses it with a clear message. A refusal is always acceptable. A wrong reading never is. Do not special-case a benchmark kernel: every construct the reader learns is read for what it means in CUDA C++ in general, or refused.',
  '2. The verifier reads CUDA source, not PTX. Inline asm is refused unless a plan item you are implementing says otherwise.',
  '3. Tiers (CONTRIBUTING.md). Tier 1 (prover search, Bend lemma libraries, tests/false_negatives) is untrusted and Bend-checked: a bug there can only lose a proof. Tier 2 (reader, lifter, claim, launcher, Bend semantics) is trusted: a bug there can prove a wrong kernel. Put a change in Tier 1 whenever it can live there. Every Tier 2 change that makes Lemma accept more comes with soundness tests in pairs: a faithful mini-kernel that is PROVED end to end against a spec (not merely lifted), and one-token mutants of it that change what the GPU computes and are refused or fail to prove. Each mutant test asserts the stage or message it is rejected for, so it cannot pass for an unrelated reason. Every Tier 1 change comes with a regression in tests/false_negatives/ plus a check that a wrong variant stays unproved.',
  '4. Keep the docstrings true. When the language the reader accepts grows, the docstrings of lemma/clang.py and lemma/kernels.py (and the text "lemma rules" prints, if it describes the construct) say so, with the reason the reading is sound.',
  '5. Ground truth is NVIDIA\'s compiler. "python benchmarks/production/nvrtc_check.py file.cu [--ptx]" compiles a text with real NVRTC on this machine (no GPU needed), as Lemma\'s launcher does (--std=c++14, CUDA toolkit and CCCL headers only). The real CUDA headers are on disk: "python benchmarks/production/nvrtc_check.py --where" prints the directories. Read them for the exact overloads and types CUDA declares, do not trust memory. A soundness test kernel or an attack kernel that NVRTC rejects proves nothing. When what the GPU computes is in doubt, compile and read the PTX. If NVRTC is missing: pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12.',
  '6. Benchmark files. Never edit a statement of a benchmarks/production/*/kernel.cu that came from upstream to make a compiler or the verifier accept it, and never edit a spec.py to follow the kernel (PORTING.md). If you think a port or a spec is wrong, write it down in that kernel\'s NOTES.md under "Proposed changes" and report it.',
  '7. Tests. Never delete, skip, xfail or weaken an existing test to get green. Failures that predate this work are listed in benchmarks/production/SUITE_BASELINE.txt (if the file is missing, the only known one is tests/test_control.py::test_scan_induction_and_partial_unroll_across_lengths). Any other failure is yours to fix.',
  '8. Speed. "lemma verify" of a benchmark kernel must stay well under 60 seconds, and the existing tests must not get noticeably slower.',
  '9. GENERALITY. A change must fix a class of problems, not the instance in front of you; the benchmark kernel is one member of the class. Before you edit, write down (in the commit message and in the docstring of the code you touch) the class: what the construct means in CUDA C++ in general (all integer widths and signedness, all pointer and const forms, every spelling of it), not what this kernel happens to write. Read the class exactly, or refuse the parts you cannot read exactly, each with a message that names the part. Write at least three variants of the construct that no benchmark kernel uses (another type, another operator, another spelling, a nesting, the same construct in a helper) and put them in tests: those that are faithful must PROVE, those whose GPU result differs must stay refused. If your change reads only the exact form this kernel writes, say so under "refused_constructs" and say why the class cannot be read soundly; do not leave it silent. Prefer the Tier 1 prover to the reader, and one rule to several special cases (for example one rule on what a callee may write through its parameters, not one per const or macro spelling). Check the reach with "python benchmarks/production/run.py --compare benchmarks/production/baseline.json": report which kernels other than yours changed verdict or first failure because of it.',
  '',
  'ENVIRONMENT. Run "export PATH=$HOME/.bend/bin:$PATH BEND_NO_TELEMETRY=1 LEMMA_DEVICE=cpu" first. There is no GPU and no nvcc. libclang 18 is the pip wheel. Targeted tests: "python -m pytest -q -p no:cacheprovider tests/test_x.py". Full suite: "python -m pytest -q -p no:cacheprovider" (about 23 minutes, and it needs "lean" on the PATH, which is installed: run targeted tests while you work and the full suite before you commit). End-to-end check of one text: "python -m lemma verify spec.py kernel.cu --kernel NAME" (exit 0 proved, 1 refused, 2 undecided; it prints the stage). tests/false_negatives/test_astra_cumsum.py and tests/test_reader_soundness.py show how tests lift and prove.',
  '',
  'SHARING THE CHECKOUT. Other agents work in /home/user/lemma at the same time, on other files (a ports lane edits benchmarks/production/<kernel>/ directories). Leave files you did not change alone. Never run "git add -A", "git add .", "git commit -a", "git stash", "git reset --hard", "git checkout -- .", "git clean", a rebase or a force-push. Commit only your own files, by path: "git add <paths>" then "git commit -m ... -- <paths>". If git reports an index lock, wait a few seconds and retry.',
  '',
  'COMMITS. End every commit message with these trailer lines, exactly:',
  ...TRAILERS,
  'Push with "git push -u origin ' + BRANCH + '" (retry up to 4 times with backoff on network errors; if the push is rejected because the remote has new commits, "git fetch origin ' + BRANCH + ' && git merge --no-edit FETCH_HEAD" and push again). Never open a pull request. Write commit messages and comments in plain, direct English, in the style of the existing ones.',
  '',
  'ECONOMY. Tokens are scarce. Read what you need and do not re-read files you have read. Run targeted tests while you work and the full suite at most twice. Do not write long reports or documents nobody asked for. docs/production-reader-design.md is a draft of design notes (what libclang and NVRTC were found to do): advice, not a binding plan.',
  '',
  'YOUR FINAL MESSAGE is data for the orchestrator, not prose for a person: fill the structured output accurately. Report failures and doubts plainly. Never claim a test passed that you did not run.',
].join('\n')

const IMPL_SCHEMA = {
  type: 'object',
  properties: {
    status: { type: 'string', enum: ['landed', 'partial', 'blocked', 'already-landed'] },
    base: { type: 'string', description: 'git SHA of HEAD before your first commit' },
    head: { type: 'string', description: 'git SHA of your last commit' },
    summary: { type: 'string', description: 'what the reader/prover now accepts and why the reading is sound, in a few sentences' },
    accepted_constructs: { type: 'array', items: { type: 'string' }, description: 'each construct newly accepted, one line each, with where in the code it is read' },
    refused_constructs: { type: 'array', items: { type: 'string' }, description: 'constructs of the item you chose to keep refusing, and why' },
    tests_added: { type: 'array', items: { type: 'string' } },
    suite: { type: 'string', description: 'the last line of the full pytest run, and any failure not in the baseline' },
    benchmark: { type: 'string', description: 'kernels whose verdict or stage or first failure changed, before -> after' },
    deviations: { type: 'string', description: 'where you departed from PLAN.md or the design doc, and why' },
    doubts: { type: 'array', items: { type: 'string' }, description: 'anything you are not sure is sound: the red team will start here' },
  },
  required: ['status', 'base', 'head', 'summary', 'suite', 'doubts'],
}

const FINDINGS_SCHEMA = {
  type: 'object',
  properties: {
    verdict: { type: 'string', enum: ['clean', 'findings'] },
    attempts: { type: 'string', description: 'what you tried, in a few lines, including what held up' },
    findings: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          severity: { type: 'string', enum: ['false-positive', 'soundness-risk', 'rule-violation', 'test-gap', 'bug', 'nit'] },
          title: { type: 'string' },
          detail: { type: 'string', description: 'what the GPU computes, what Lemma read or proved, and why they differ; or what rule is broken' },
          reproducer: { type: 'string', description: 'absolute paths of the files and the exact command, or the file and line' },
          suggested_fix: { type: 'string' },
        },
        required: ['severity', 'title', 'detail'],
      },
    },
  },
  required: ['verdict', 'findings'],
}

const FIX_SCHEMA = {
  type: 'object',
  properties: {
    head: { type: 'string', description: 'git SHA of your last commit' },
    resolved: { type: 'array', items: { type: 'string' }, description: 'finding title -> how it was fixed, and the regression test that pins it' },
    disabled: { type: 'array', items: { type: 'string' }, description: 'constructs you made the reader refuse again because they could not be made sound' },
    disputed: { type: 'array', items: { type: 'string' }, description: 'findings you believe are wrong, with the evidence (NVRTC output, PTX, the standard)' },
    suite: { type: 'string' },
  },
  required: ['head', 'resolved', 'suite'],
}

const SIDE_SCHEMA = {
  type: 'object',
  properties: {
    status: { type: 'string', enum: ['done', 'partial', 'blocked'] },
    tag: { type: 'string', description: 'the side-done/... tag you created, or empty' },
    summary: { type: 'string' },
    files: { type: 'array', items: { type: 'string' } },
    notes_for_main_lane: { type: 'string', description: 'what the trusted-reader agents should know: IR shapes the prover now expects, gaps you found' },
  },
  required: ['status', 'summary'],
}

const PORT_SCHEMA = {
  type: 'object',
  properties: {
    status: { type: 'string', enum: ['nvrtc-ok', 'needs-statement-change', 'blocked'] },
    std: { type: 'string', description: 'c++14 or c++17' },
    changes: { type: 'array', items: { type: 'string' }, description: 'each scaffolding change, one line' },
    statement_changes_needed: { type: 'array', items: { type: 'string' }, description: 'upstream statements NVRTC rejects, which you did NOT change' },
    commit: { type: 'string' },
  },
  required: ['status', 'changes'],
}

function idem(marker) {
  return 'FIRST: run "git log --oneline -60". If a commit whose subject starts with "' + marker + '" is already there, this work has landed in an earlier run: verify it quickly (targeted tests, and that the tree is clean for those files) and report it instead of redoing it.'
}

function mergeSide() {
  return 'MERGE FINISHED SIDE WORK. Other agents finish Tier 1 and tooling work in git worktrees and mark it with tags named side-done/<id>. For each tag printed by "git tag -l \'side-done/*\'" that is not already an ancestor of HEAD ("git merge-base --is-ancestor <tag> HEAD"), run "git merge --no-edit <tag>", resolve any conflict by keeping both sides\' intent, and run the tests the merged work added. Do this before you start, when your own files are clean.'
}

function interrupted() {
  return 'INTERRUPTED WORK. If "git status" shows uncommitted changes under lemma/, tests/ or docs/ that you did not make, an earlier agent on this lane was cut off mid-item. Read the diff. If it is a sound, coherent start on YOUR item, continue from it. Otherwise save it with "git diff -- lemma tests docs > ' + SCRATCH + '/interrupted-$(date +%s).patch" and restore those files one by one with "git checkout -- <file>". Uncommitted changes under benchmarks/production/<kernel>/ belong to the ports lane: leave them. The same holds for a commit at the top of "git log" whose subject starts with "[wip]": it is an UNREVIEWED snapshot of a cut-off agent\'s work, saved so it would not be lost. Nobody has reviewed it, mutation-tested it or run the full suite on it. Read its diff ("git show --stat", then the files) as critically as you would a stranger\'s patch; continue from it if it is sound, fix it with new commits where it is not, or undo it with "git revert" (never a reset). Its changes to trusted files need the same soundness test pairs as your own, so add the ones that are missing.'
}

function designPrompt() {
  return [
    COMMON, '',
    'YOUR TASK: write the design for the trusted reader work of PLAN.md waves 1 to 5 (items I1 to I16a and the prover items next to them), as docs/production-reader-design.md. Implementers, each a fresh agent, will follow it one item at a time, so it must keep a chain of independent agents coherent.',
    idem('[design]'),
    '',
    'Read first, completely: lemma/clang.py, lemma/libclang_tree.py, lemma/kernels.py (all of it: the value domain of the symbolic executor, frames, _Pointer, _Array, _Store, loops, branches, inline, finish), lemma/ipoly.py, lemma/gpu.py (how a text is compiled and launched), benchmarks/production/PLAN.md sections 0 to 3 and 6, benchmarks/production/PORTING.md, tests/test_reader_soundness.py, and these ports with their NOTES.md: vllm-silu-and-mul, torch-depthwise, vllm-rotary, vllm-rmsnorm, openfold-softmax, torch-softmax, d01_fused_adamw, torch-groupnorm, torch-layernorm, d03_layernorm_bwd.',
    '',
    'Probe before you decide. With small scripts under ' + SCRATCH + '/design/ find out what libclang (the pip wheel, through clang.cindex as libclang_tree uses it) actually exposes for: struct and member access, member function calls and operator(), lambdas and their captures, references, constructors and brace initialisation, function templates called with deduced arguments (libclang does not walk instantiated bodies: say what that means for vectorize_read_with_alignment-style helpers and which ports are affected), constexpr evaluation, namespaces and using-directives, typedef chains, reinterpret_cast, unary * and &, pointer arithmetic, 64-bit integer types. And find out with nvrtc_check.py what NVRTC itself declares: the vector types and make_* functions, __ldg, min/max overloads, rsqrtf, the shuffles.',
    '',
    'The document must settle, with reasons:',
    '- The representation of every new kind of value in the reader tree (clang.Node) and in the executor (kernels._Kernel): 64-bit and unsigned integers with per-type ranges, struct values and member arrays, references and out-parameters, pointer locals as base plus offset, lambdas and functors as closures, vector types as lanes, uniform compile-time constants. Prefer extending the executor\'s value domain to a separate syntactic rewriting pass, unless you find a strong reason not to. State the invariants each representation keeps.',
    '- For each item I1 to I16a: exactly which constructs are accepted, in which file and function, what each means in CUDA C++, what is refused, and the soundness argument in a few lines. Where PLAN.md and PORTING.md differ, PORTING.md wins (no host headers: say which toolkit/CCCL headers are allowlisted, and that each is modelled by declarations the reader shows clang in place of the header, checked against the real header on disk).',
    '- How the reader keeps agreeing with NVRTC, which is a different front end from clang: the exact-argument-type rule for calls already in clang.py, overload sets, integer conversion rules, evaluation order, the dialect (the launcher compiles with --std=c++14: say what staying on c++14 costs and whether any wave 1 to 5 port needs c++17).',
    '- The order of work and the interfaces between items, so each implementer knows what the one before left and what the next expects.',
    '- A test plan: where soundness pairs live, how a faithful mini-kernel is proved end to end in a test, the standard mutants per construct.',
    '- A short list of the hardest soundness questions, for the red team.',
    'Keep it under 700 lines. Be concrete: name functions, give the Node shapes, give two or three worked examples (silu\'s vector load and store, rmsnorm\'s lambda passed to a template helper, a struct accumulator). Do not implement anything in lemma/.',
    '',
    'Commit docs/production-reader-design.md with a subject that starts with "[design]", and push.',
    'Return: the path, the main decisions in ten lines, and the open questions.',
  ].join('\n')
}

function criticPrompt(design) {
  return [
    COMMON, '',
    'YOUR TASK: you are the soundness critic of docs/production-reader-design.md, which another agent just wrote (its summary: ' + JSON.stringify(design || 'none returned').slice(0, 3000) + ').',
    idem('[design-review]'),
    'Read the document, then the code it changes (lemma/clang.py, lemma/libclang_tree.py, lemma/kernels.py, lemma/ipoly.py), and PLAN.md waves 1 to 5.',
    'Attack the design, not the prose. For every construct it proposes to accept, look for a CUDA text that NVRTC compiles (check with nvrtc_check.py) and whose GPU behaviour differs from the proposed reading: aliasing through references and pointers, order of evaluation, integer conversions and overflow per type, unsigned wrap-around, struct copies and lifetime, lambda capture by value versus by reference, overload resolution differences between clang with a prelude and NVRTC with its real headers, alignment faults, data races the reading assumes away, undefined behaviour the reading gives a meaning to. Check that every claim about libclang or NVRTC in the document is true by running a probe under ' + SCRATCH + '/design-review/.',
    'Then edit the document directly: fix each hole (tighten the accepted set or add the missing obligation), correct each false claim, and add a section "Review notes" listing what you changed and what remains open. Do not make it longer than it needs to be, and do not implement anything in lemma/.',
    'Commit with a subject that starts with "[design-review]", and push.',
    'Return your findings: verdict, and each hole you found with its severity.',
  ].join('\n')
}

function implPrompt(it, retry) {
  return [
    COMMON, '',
    'YOUR TASK: implement plan item ' + it.id + ' (' + it.title + '), layer ' + it.layer + '.' + (retry ? ' An earlier agent on this item was cut off before it reported: see INTERRUPTED WORK below.' : ''),
    idem('[' + it.id + ']'),
    mergeSide(),
    interrupted(),
    '',
    'Read: PLAN.md item ' + it.id + ' (what Lemma must learn, the soundness risks, the minimum mutation tests, the kernels it is critical for), the part of docs/production-reader-design.md about it (if you depart from the design, say why and update the document), and the benchmark kernels that need it: ' + it.critical + '.',
    'Notes from the orchestrator for this item:',
    it.notes,
    '',
    'How to work:',
    '1. Write the soundness tests first: for each construct you will accept, the faithful mini-kernel proved end to end, and the mutants that must be refused or fail to prove (PLAN.md lists the minimum set; add the ones the design document lists). Check with nvrtc_check.py that every test kernel, faithful or mutant, is a text NVRTC accepts, unless the test is about a text both must refuse.',
    '2. Implement the smallest change that reads the constructs for what they mean in general. Where a case is hard to get exactly right, refuse it with a message that says what is not read. Fail closed: an unknown cursor kind, type, conversion or callee stays refused.',
    '3. Run the targeted tests, then the full suite. Then "python benchmarks/production/run.py --json benchmarks/production/baseline.json" and compare with the committed baseline.json: no kernel may get a worse verdict, and note every kernel whose first failure moved.',
    '4. Update the docstrings (rule 4) and, if you departed from it, the design document.',
    '5. Commit your files by path with a subject that starts with "[' + it.id + ']" (include benchmarks/production/baseline.json), and push. Record the SHA of HEAD before your first commit as "base" and after your last as "head".',
    'Under "doubts" list honestly everything you are not sure is sound. Two other agents will attack and audit your commit next, and they start from that list.',
  ].join('\n')
}

function attackPrompt(id, what, impl) {
  return [
    COMMON, '',
    'YOUR TASK: red team. An implementer just landed "' + id + '" (' + what + ') in commits ' + (impl && impl.base) + '..' + (impl && impl.head) + ' ("git log --oneline ' + (impl && impl.base) + '..' + (impl && impl.head) + '", "git diff ' + (impl && impl.base) + ' ' + (impl && impl.head) + ' -- lemma tests"). Its own report: ' + JSON.stringify(impl || {}).slice(0, 6000),
    '',
    'Break it. Find a CUDA text that NVRTC accepts and for which Lemma now reports PROVED although the GPU computes something other than the spec. That is a false positive, the one thing this project must never have.',
    'Method:',
    '- Work under ' + SCRATCH + '/attacks/' + id.replace(/[^A-Za-z0-9_.-]/g, '_') + '/ (create it). Do not add files to the repository. Do not change lemma/.',
    '- The decisive experiment for a suspected misreading: write a kernel K whose true GPU behaviour is S_true, guess how the reader might misread it as S_wrong, and write the spec for S_wrong. If "python -m lemma verify" says PROVED, you have a false positive. Also print what the reader lifted ("python -m lemma verify" output, or call lemma.kernels.lift in a script) and compare it with the true behaviour directly.',
    '- Every attack kernel must compile under real NVRTC (nvrtc_check.py). When what the GPU computes is in doubt, read the PTX (--ptx) or reason from the C++ standard and the CUDA headers on disk, and say which.',
    '- Make at least 15 distinct attempts, aimed at what the commit newly accepts and at how it interacts with what was accepted before: the implementer\'s own doubts first, then differences between clang and NVRTC (preprocessor, comments, overload resolution against NVRTC\'s real headers, integer widths, promotions, unsigned wrap-around, overflow), order of evaluation and side effects, aliasing, alignment, data races between threads and blocks, undefined behaviour given a meaning, constructs that are accepted but silently ignored, and one-token mutants of the benchmark kernels the item is critical for.',
    '- Also report a false refusal or a crash of the verifier you hit on the way, as severity "bug", but spend your effort on soundness.',
    'Report each finding with severity "false-positive" (demonstrated: PROVED on a wrong kernel, or a lift that differs from the GPU), "soundness-risk" (reasoned, no reproducer yet), or "bug". Give absolute paths and the exact command for each reproducer. If everything held, say verdict "clean" and list what you tried.',
  ].join('\n')
}

function auditPrompt(id, what, impl) {
  return [
    COMMON, '',
    'YOUR TASK: audit. An implementer just landed "' + id + '" (' + what + ') in commits ' + (impl && impl.base) + '..' + (impl && impl.head) + '. Its own report: ' + JSON.stringify(impl || {}).slice(0, 6000),
    '',
    'Read the whole diff ("git diff ' + (impl && impl.base) + ' ' + (impl && impl.head) + '"), line by line, with the surrounding code. Do not change files: report.',
    'For every construct the diff makes the reader or the claim accept:',
    '- State what it means in CUDA C++ (check the real headers with nvrtc_check.py --where, or the standard), and check that the reading is that meaning in every case the code lets through, or that the remaining cases are refused. Look for the unstated assumption: a type that is assumed, a conversion that is dropped, a side effect read once that C++ runs twice or not at all, an alias, an order of evaluation, a bound that is not checked, a default branch that accepts.',
    '- Check that the change fails closed: unknown kinds, types, casts and callees are still refused.',
    '- Check that no special case keys on a benchmark kernel\'s names or shapes.',
    'For the tests: is every newly accepted construct covered by a faithful kernel that is PROVED end to end, and by mutants? Is each mutant rejected for the intended reason (run it and read the message), and would the test still pass if the feature were wrong? Does each test kernel compile under NVRTC? Was any existing test deleted, skipped, xfailed or weakened ("git diff ' + (impl && impl.base) + ' ' + (impl && impl.head) + ' -- tests")?',
    'For the rules: are the docstrings of clang.py and kernels.py still true and do they describe the new language? Was any statement of a benchmarks/production/*/kernel.cu or any spec.py changed (rule 6)? Is new trusted code in Tier 2 that could have lived in Tier 1? Did the full suite and the benchmark really run (re-run the new tests yourself, and "python benchmarks/production/run.py" for two or three affected kernels)?',
    'Severities: "false-positive" or "soundness-risk" for a wrong or unjustified reading, "rule-violation", "test-gap", "bug" (a regression or false refusal), "nit" (style; these are dropped). Give file and line for each. If the commit is sound and well tested, say verdict "clean".',
  ].join('\n')
}

function fixPrompt(id, what, findings, round, last) {
  return [
    COMMON, '',
    'YOUR TASK: fix the findings on "' + id + '" (' + what + '), round ' + round + '.' + (last ? ' THIS IS THE LAST ROUND: anything you cannot make sound now, you remove, by making the reader refuse the construct again.' : ''),
    idem('[' + id + '-fix' + round + ']'),
    interrupted(),
    'Findings from the red team and the auditor (JSON):',
    JSON.stringify(findings).slice(0, 30000),
    '',
    'For each finding: reproduce it first. If it is real, fix the cause in the right place, never the symptom: a false positive or soundness risk is fixed by reading the construct correctly or refusing it, not by refusing the one reproducer. Add a regression test for each (the reproducer as a test that must be refused or fail to prove, in the soundness tests; copy attack kernels from the scratch directory into the test as text). Close test gaps and rule violations as stated. If you believe a finding is wrong, do not act on it: list it under "disputed" with the evidence (NVRTC output, PTX, the standard, the header).',
    'Then run the full suite and "python benchmarks/production/run.py --json benchmarks/production/baseline.json", keep the docstrings and the design document true, commit by path with a subject that starts with "[' + id + '-fix' + round + ']", and push.',
  ].join('\n')
}

function confirmPrompt(id, what, findings, fix, round) {
  return [
    COMMON, '',
    'YOUR TASK: confirm the fixes on "' + id + '" (' + what + '), round ' + round + '. Do not change files: report.',
    'The findings were (JSON): ' + JSON.stringify(findings).slice(0, 20000),
    'The fixer reports (JSON): ' + JSON.stringify(fix || {}).slice(0, 8000),
    'For each finding: re-run its reproducer and confirm it is now refused or fails to prove for the right reason, then try three variations of it (a different spelling of the same trick), each checked with nvrtc_check.py. For each construct the fixer says it disabled, confirm the reader refuses it. For each finding the fixer disputes, judge the evidence yourself and say who is right. Check that the fix did not weaken a test and did not key on the reproducer\'s names. Check "git status" is clean for lemma/ and tests/.',
    'Return only what is still open: findings that are not resolved, variations that get through, and new problems the fix introduced, with reproducers. If all is resolved, verdict "clean" with an empty list.',
  ].join('\n')
}

function closePrompt(t, open) {
  return [
    COMMON, '',
    'YOUR TASK: drive the benchmark kernel "' + t.kernel + '" to PROVED: "python benchmarks/production/run.py ' + t.kernel + '" must print "proved" with "nvrtc:ok", in well under 60 seconds.',
    idem('[close:' + t.kernel + ']'),
    mergeSide(),
    interrupted(),
    'Read benchmarks/production/' + t.kernel + '/ (kernel.cu, spec.py, NOTES.md, meta.json), PLAN.md section 3 (its critical path), and docs/production-reader-design.md.',
    'Notes from the orchestrator: ' + t.notes,
    (open && open.length) ? ('Open soundness findings from earlier items, which you must not rely on and should fix if they are in your way: ' + JSON.stringify(open).slice(0, 6000)) : '',
    '',
    'Loop: run the verifier, read the refusal, decide where the missing piece belongs (reader, lifter, claim, prover, or the port\'s scaffolding), and add it under the rules above: general readings only, Tier 1 when possible, soundness test pairs for every Tier 2 change, false-negative regressions for every Tier 1 change. "python -m lemma verify" with the kernel\'s spec prints the stage and the first failure; lemma.kernels.lift in a script shows what was lifted; compare it with the spec ("python -m lemma spec spec.py").',
    'The port itself: the text must be accepted by NVRTC (PORTING.md). You may fix scaffolding (includes, typedefs, "// lemma:" lines) and must record each change in NOTES.md. You may not change an upstream statement or bend the spec. If the kernel can only be proved by changing either, stop and report that as blocked, with the exact statement.',
    'When it is proved: (1) if benchmarks/production/mutate.py exists, run it on this kernel and investigate every surviving mutant: a survivor is a false positive unless you can show the mutant computes the same function (say why in NOTES.md). If the tool does not exist, write at least 12 one-token mutants of kernel.cu by hand under ' + SCRATCH + '/mutants/' + t.kernel + '/ (operators, index offsets, loop bounds, constants, lane order, a dropped barrier), check each compiles under NVRTC, and confirm none is proved. (2) Add an end-to-end test that proves the benchmark kernel as it stands (reading the files from benchmarks/production/' + t.kernel + '/), and two or three of the mutants as tests that must not be proved. (3) Run the full suite and "python benchmarks/production/run.py --json benchmarks/production/baseline.json".',
    'Commit by path with a subject that starts with "[close:' + t.kernel + ']", and push. If you could not get it proved, commit the sound progress you made anyway, and report status "partial" or "blocked" with the exact remaining refusal and what it needs.',
  ].join('\n')
}

function portPrompt(s) {
  return [
    COMMON, '',
    'YOUR TASK (ports lane): make benchmarks/production/' + s.name + '/kernel.cu a text that real NVRTC accepts, under benchmarks/production/PORTING.md, changing scaffolding only.',
    idem('[port:' + s.name + ']'),
    'Read PORTING.md, then the port (kernel.cu, NOTES.md, meta.json, spec.py). Run "python benchmarks/production/nvrtc_check.py benchmarks/production/' + s.name + '/kernel.cu -v". Fetch the upstream file at the pinned commit (the "source" URL in meta.json; use the raw.githubusercontent.com form with curl) into ' + SCRATCH + '/upstream/' + s.name + '/ to see which headers and library calls the original uses.',
    'Fix what NVRTC rejects, by scaffolding only: remove host includes and name fixed-width integers by typedef; delete port-written declarations of things NVRTC already has (float2/float4/int4, __half2, shuffles, __ldg, min/max, math, atomics, size_t); replace port-written stubs of library classes by the real header (<cub/block/block_reduce.cuh> and the like, <cooperative_groups.h>, <cuda/std/limits> with "namespace std { using namespace ::cuda::std; }") so the call is the real library\'s; add a missing declaration the code needs. Try --std=c++14 first; if the code itself needs C++17, set "std": "c++17" in meta.json.',
    'You must not change any statement inside a function body that came from upstream, nor a helper inlined from upstream: not its arithmetic, loops, indexing, synchronisation, types of its locals, or the primitives it calls. If NVRTC rejects such a statement (and not the scaffolding around it), do not touch it: report status "needs-statement-change" and quote the statement and the error. Compare with the upstream file to tell upstream code from port scaffolding.',
    'Do not touch spec.py. Check "python benchmarks/production/run.py ' + s.name + '" still runs (its verdict will still be refused; NVRTC must say ok). Update NOTES.md: a section "NVRTC" listing each scaffolding change. Do not touch lemma/, tests/ or baseline.json.',
    'Commit only this directory: "git add benchmarks/production/' + s.name + '" then "git commit -m \'[port:' + s.name + '] ...\' -- benchmarks/production/' + s.name + '", and push.',
  ].join('\n')
}

function portAuditPrompt(s) {
  return [
    COMMON, '',
    'YOUR TASK (ports lane): audit the NVRTC clean-up of these ports: ' + s.names.join(', ') + '.',
    idem('[port-audit:' + s.id + ']'),
    'For each, read the commit whose subject starts with "[port:<name>]" ("git log --oneline --grep=\'\\[port:\' -- benchmarks/production/<name>", then "git show"). Check, against the upstream file at the pinned commit (the "source" URL in meta.json; fetch the raw file into ' + SCRATCH + '/upstream/<name>/): (1) the diff changes scaffolding only (includes, typedefs, using lines, declarations, "// lemma:" lines) and no upstream statement; (2) each stub that was replaced by a real header now calls the same library entity the upstream code calls, with the same template arguments; (3) each typedef has the width and signedness the upstream type has on Linux x86-64 (int64_t is 64-bit signed, and so on); (4) the text compiles: "python benchmarks/production/nvrtc_check.py benchmarks/production/<name>/kernel.cu"; (5) NOTES.md lists the changes; (6) spec.py is untouched.',
    'Fix scaffolding problems yourself and restore any upstream statement that was edited (then report the port as needing a statement change if NVRTC rejects the original). Commit by path with a subject that starts with "[port-audit:' + s.id + ']", and push. If nothing needed fixing, make no commit.',
    'Return findings: one per problem you found (fixed or not), severity "rule-violation" for an edited upstream statement.',
  ].join('\n')
}

function sidePrompt(s) {
  return [
    COMMON, '',
    'YOU WORK IN YOUR OWN GIT WORKTREE (your current directory), not in /home/user/lemma, so the trusted-reader agents do not disturb you. Run "export PYTHONPATH=$PWD" and check that "python -c \'import lemma; print(lemma.__file__)\'" prints a path inside your worktree, also under pytest. You may use "git add -A" here: the worktree is yours. Do not push. When you are done and your tests pass, commit and mark the commit for merging with "git tag -f side-done/' + s.id + ' HEAD": a main-lane agent will merge that tag. Keep the change mergeable: touch only the files your task needs.',
    '',
    'YOUR TASK (' + s.id + ': ' + s.title + '):',
    s.brief,
    '',
    'Return: status, the tag, the files you changed, and notes for the main lane.',
  ].join('\n')
}


function reviewPrompt(id, what, impl, from) {
  return [
    COMMON, '',
    'YOUR TASK: red team, audit and generality check, in one. An agent just landed "' + id + '" (' + what + ') in commits ' + from + '..' + impl.head + ' ("git log --oneline ' + from + '..' + impl.head + '", "git diff ' + from + ' ' + impl.head + ' -- lemma tests docs benchmarks"). The range starts at the last reviewed commit, so it may include commits the reporting agent built on and did not write: a "[wip]" snapshot of a cut-off agent\'s work, or a "-fix1" commit that answered an earlier review. They are in scope and nobody has reviewed them. Its own report: ' + JSON.stringify(impl).slice(0, 6000),
    'Do not change files in the repository: report. Work under ' + SCRATCH + '/attacks/' + id.replace(/[^A-Za-z0-9_.-]/g, '_') + '/.',
    '',
    'PART 1, break it. Find a CUDA text that real NVRTC accepts (nvrtc_check.py) and for which Lemma now reports PROVED although the GPU computes something other than the spec. The decisive experiment: write a kernel K whose true GPU behaviour is S_true, guess how the reader might misread it as S_wrong, write the spec for S_wrong, and run "python -m lemma verify". PROVED means a false positive. Make at least 12 distinct attempts aimed at what the commit newly accepts: the agent\'s own doubts first, then differences between clang and NVRTC (comments and line splicing, overload resolution against the real headers, integer widths, promotions, unsigned wrap-around, overflow), order of evaluation and side effects, aliasing through pointers and references, struct copies, alignment, lane order of vector loads and stores, several stores into one output that overlap or leave a gap, races between threads, constructs accepted but silently ignored, and one-token mutants of the benchmark kernel. When what the GPU computes is in doubt, read the PTX (--ptx) or the headers on disk.',
    'PART 2, audit the diff. Read it line by line. For each construct the reader or claim newly accepts: does the reading match what it means in CUDA C++ in every case the code lets through, and are the other cases refused (fail closed: unknown kinds, types, casts and callees stay refused)? Does anything key on a benchmark kernel\'s names or shapes? Tests: is every newly accepted construct covered by a faithful kernel PROVED end to end and by mutants that are rejected for the intended reason (run a few)? Was any existing test deleted, skipped, xfailed or weakened? Rules: are the docstrings of clang.py and kernels.py still true? In benchmarks/production/*/kernel.cu, is every change scaffolding only (compare with the upstream file at the "source" URL in meta.json when a kernel.cu changed), and is every spec.py untouched? Re-run the new tests and "python benchmarks/production/run.py" for the kernel concerned.',
    'PART 3, generality. For each construct the commits newly read: what class does the code cover (every width, signedness, qualifier and spelling the language allows), and what does it cover only because the benchmark writes it that way? Write three variants outside the benchmarks: a faithful one that should be PROVED and, if it is refused, report it as a "test-gap" (a false negative of the class, with the exact refusal); and a one-token mutant that must stay refused. Does the change add a special case that a single rule would replace (several spellings of one hole)? Did the change move the first failure of any other kernel ("python benchmarks/production/run.py --compare benchmarks/production/baseline.json")? Report an instance-only fix as "test-gap" with the class it should have covered.',
    'Severities: "false-positive" (demonstrated: PROVED on a wrong kernel, or a lift that differs from the GPU), "soundness-risk" (reasoned, no reproducer), "rule-violation", "test-gap", "bug" (a regression, crash or false refusal), "nit" (dropped). Give absolute paths and exact commands for reproducers, file and line for audit findings. If all held, verdict "clean" with what you tried.',
  ].join('\n')
}

function leanFixPrompt(id, what, findings) {
  return fixPrompt(id, what, findings, 1, true) + '\nThere is no later confirmation round: before you finish, re-run every reproducer and two variations of each, and say under "resolved" what each now does.'
}

function m0bPrompt() {
  return 'An earlier agent wrote a first version of the tool before it was stopped: copy ' + SCRATCH + '/salvage/mutate.py to benchmarks/production/mutate.py in your worktree, read it, and finish the job below from there (fix what is wrong, add the test, keep it small). ' + A.m0brief
}

const out = { targets: [], side: [] }
const open = [
  { item: 'torch-depthwise', severity: 'test-gap', title: 'Readings accepted without a faithful kernel plus mutants', detail: 'No pair yet for: the comma statement outside a for increment (clang.py), initialised bool locals, unary minus on an int, -= and *= on an int that may be negative, a negative int passed to or returned from a __device__ function; and no test of gpu.py refusing to launch a kernel that takes a tensor accessor. Listed in benchmarks/production/torch-depthwise/NOTES.md. Add the pairs to tests/test_clipped_windows.py if you touch that code.' },
]
// Last commit a review has covered. Reviews read lastHead..head, so nothing between two items escapes review.
let lastHead = '2405fc03c9156b1f5bb6ac9bfc34875959365d43'

const DONE = ['vllm-silu-and-mul', 'torch-depthwise']   // landed, reviewed and fixed in earlier runs

async function mainLane() {
  for (const t of A.targets.filter(t => !DONE.includes(t.kernel))) {
    // Sonnet does the bulk of the work; the session model takes over only where Sonnet could not finish.
    let close = await agent(closePrompt(t, open) + '\nAn earlier agent on this task may have been cut off before it reported: see INTERRUPTED WORK, and if the kernel already proves with the uncommitted work, verify that work, finish the remaining steps and commit.', { label: 'close:' + t.kernel, phase: 'Close', schema: IMPL_SCHEMA, model: 'sonnet' })
    if (!close || close.status === 'partial' || close.status === 'blocked') {
      log('close:' + t.kernel + ': ' + (close ? close.status : 'no report') + ' on Sonnet, escalating once')
      const prior = close ? ' A first agent stopped with status ' + close.status + ': ' + JSON.stringify(close).slice(0, 4000) + ' Continue from its commits and judge its changes to trusted files as critically as your own.' : ' An earlier agent on this task was cut off before it reported: see INTERRUPTED WORK.'
      const second = await agent(closePrompt(t, open) + '\n' + prior, { label: 'close:' + t.kernel + ':escalated', phase: 'Close', schema: IMPL_SCHEMA })
      if (second) {
        if (close && close.base) second.base = close.base
        close = second
      }
    }
    const rec = { kernel: t.kernel, close, review: null, fix: null }
    out.targets.push(rec)
    log('close:' + t.kernel + ': ' + (close ? close.status + ' | ' + (close.benchmark || '').slice(0, 200) : 'no report'))
    if (!close || !close.head || close.head === lastHead) continue
    const from = lastHead
    const review = await agent(reviewPrompt('close:' + t.kernel, 'driving ' + t.kernel + ' to PROVED', close, from), { label: 'review:' + t.kernel, phase: 'Review', schema: FINDINGS_SCHEMA })
    rec.review = review
    lastHead = close.head
    const findings = ((review && review.findings) || []).filter(f => f && f.severity !== 'nit')
    if (!findings.length) continue
    const grave = findings.some(f => f.severity === 'false-positive' || f.severity === 'soundness-risk')
    log('close:' + t.kernel + ': ' + findings.length + ' finding(s): ' + findings.map(f => f.severity + ' ' + f.title).join('; ').slice(0, 600))
    const opts = { label: 'fix:' + t.kernel, phase: 'Fix', schema: FIX_SCHEMA }
    if (!grave) opts.model = 'sonnet'
    const fix = await agent(leanFixPrompt('close:' + t.kernel, 'driving ' + t.kernel + ' to PROVED', findings), opts)
    rec.fix = fix
    if (fix && fix.head) lastHead = fix.head
    if (!fix) for (const f of findings) open.push({ item: t.kernel, severity: f.severity, title: f.title, detail: f.detail })
    else for (const d of (fix.disputed || [])) open.push({ item: t.kernel, disputed: d })
  }
}

async function sideLane() {
  for (const s of (A.side || [])) {
    let r = null
    if (s.kind === 'port') r = await agent(portPrompt(s), { label: 'port:' + s.name, phase: 'Side', schema: PORT_SCHEMA, model: 'sonnet' })
    else if (s.kind === 'm0b') r = await agent(sidePrompt({ id: 'M0', title: 'mutation testing tool for the benchmark', brief: m0bPrompt() }), { label: 'side:M0', phase: 'Side', schema: SIDE_SCHEMA, isolation: 'worktree', model: 'sonnet' })
    out.side.push({ id: s.name || s.kind, result: r })
    log('side ' + (s.name || s.kind) + ': ' + (r ? r.status : 'no report'))
  }
}

await mainLane()
out.open = open
return out
