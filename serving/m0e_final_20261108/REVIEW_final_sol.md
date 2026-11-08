# Independent final review: Muse Spark WGS serving patch

RESHAPE FIRST: mergeability is blocking.

Written 2026-11-08 22:32:42 UTC after date -u. Target: serving/m0e_final_20261108/patch.diff, MD5 **b40bb0c604e9512c285965d8f0f7b1e2**, **245,167 bytes**. Reviewer: Sol, acting as the review sub-agent. The parallel final Opus review was not opened.

**Evidence convention.** MEASURED means inspected source, a CPU computation here, or a specifically named retained receipt; it does not mean I ran a GPU. CLAIMED marks interpretation, recommendations, estimates and predicted behavior. D:n means **line n of this target patch.diff**, not the resulting source-file line. B:path:n means the pinned **a55ab7d5** source, read with git show or exported into scratch, never the old working-tree overlay. Maintainer acceptance is a CLAIMED judgment, not a measured organizer disqualification.

I found **no new demonstrated numerical or precision defect** in these bytes. The finalizer delta is correct, and the real-weight evidence is materially better than the predecessors'. It does not discharge the separate requirement for a reviewable SGLang PR. The three issues below block my endorsement for a **scored submission** on that requirement. They establish neither a harness exploit nor an intrinsic ban on an authorized diagnostic service check. The stage gates still apply to that check.

## Numbered blocking issues

### 1. No delivered regression tests for a default-on asynchronous backend

**MEASURED evidence:** the complete 14-file inventory from check_patch.py --json contains implementation only. Default activation is D:9-11; direct forward dispatch is D:4815-4822; success discards six checkpoint parameters at D:4861-4866. Production startup checks at D:4380-4780 are not a regression suite for the implementation, admission policy, graph reuse or future changes to those checks. Their documented blind spots are D:4383-4386.

The separate v12 fixtures are useful: I ran them on the **final applied tree**, and **89/89 passed**. A recipient applying patch.diff receives none of them. They also depend on this challenge repository, a predecessor patch, retained data and stubs; they are not a self-contained SGLang test companion. B:docs/docs/developer_guide/contribution_guide.mdx:38-47 requests focused regression coverage; B:test/README.md describes registered unit/kernel runners.

**CLAIMED consequence:** maintainers cannot safely maintain this default-on persistent kernel and its fallback/lifecycle contract from an external qualification report alone. A startup gate cannot test whether its own rejection policy or coverage regressed. This is a mergeability blocker, not a claim that current tests failed.

**Smallest fix (CLAIMED):** deliver self-contained tests for packing/inverse, norm/rounding, numerical rejection and integrity stops, first/failed mixed-check state, mixed fast/stock update refusal, launcher alignment/chunk dispatch, and actual CUDA-graph scratch reuse/tails. Include real-kernel numerical and negative-control coverage, not only a stand-in. Put reusable tests under permitted python/sglang/test/ if they must travel in the challenge patch, with ordinary test/registered/... CI entry points in a concrete companion PR/patch. Top-level registered tests are outside the allowed submission prefix; that explains a companion, not the absence of deliverable tests.

**Disposition:** BLOCKING for scored submission/PR endorsement. CI-location housekeeping after a complete runnable companion exists can be later cleanup. Do not relax startup gates to reduce the test burden.

### 2. The second scheduling build retains an unjustified kernel-board load split

**MEASURED evidence:** D:4233-4236 explicitly says SMALL_T=(4,32) came unchanged from the kernel-track decode file and has **no serving measurement** behind it. D:4359-4362 uses the range for every launch, including prefill tails; D:599-604 builds eager/deferred readiness alternatives. With eight-token DFlash verification, widths 8/32/128/256 split the four scored concurrencies at that boundary. D:2083-2086 additionally retains occupancy-cost provenance fitted at bs96..256 with named bs32/128/256 gains. Those tables index **local job occupancy**, not request concurrency (D:2096-2097), which is a meaningful point in their favor.

**CLAIMED interpretation:** shape dispatch and measured occupancy tables are normal optimization techniques. This is **not proof of judge detection or cheating**. However, expressly retaining an inherited range without a general-serving basis leaves the no-workload/load-level-special-casing requirement unresolved (organizer_snapshot_20261105/rules_rendered.txt:65). A comment acknowledging the missing justification does not supply it. Under the team's conservative reading, this blocks scored endorsement.

**Smallest fix (CLAIMED):** use one scheduling policy for all widths, or supply a workload-independent causal explanation plus graph measurements across nearby widths, eight-token serving buckets, routing occupancies and chunk tails. Explain the occupancy cost table on the same basis. Do not merely erase provenance comments or replace these literals with newly fitted scored-load thresholds. Removing a build changes actual dispatch and needs requalification.

**Disposition:** BLOCKING for scored submission. Model dimensions, CHUNK_TOKENS=384 and the existence of small/large kernels are not independently declared illegal. Confidence is high in the source observation, moderate in the maintainer/organizer interpretation.

### 3. Native/build reshape remains incomplete despite the file split

**MEASURED evidence:** D:550-604 supports WGS with FAST1=0 and six scale/readiness combinations. D:781-868 nevertheless retains disabled FAST1 startup, D:1114-1188 inactive alternate finalizers, and D:2824-2852 old skinny/fat dispatch. Independently preprocessing all six supported combinations with **g++ preprocessing only** gives **609 of 2,338 marked code lines excluded in every combination**, with **1,729** surviving the union. This is a lower bound on dead code, not a CUDA compile or a reachability proof. D:3182-3185 also has an unconditional return followed by an obsolete decode assignment.

The split remains textual concatenation (D:576-581): D:2857-2864 leaves ss_cur() open, and D:761 closes it in another file. D:2885-2888 describes MAIN/TINY/TINY2/MID builds this host no longer compiles. Native files have **982/1,534/438/126/9 physical lines**; the patch is **+4,772/-0** overall. Size alone is not the finding.

The 222-line private loader at D:512-733 reimplements source assembly, cache naming, child compilation, process-group timeout and import. The pinned python/sglang/kernels/README.md:12-66 describes callable operators under sglang.kernels.ops and shared infrastructure in kernels/jit; B:python/sglang/kernels/jit/utils/compile/loader.py:48-130 already supplies the common loader/cache entry point. Runtime admission and buffer ownership belong in srt; the callable kernel and all compiler machinery need not live there too.

**CLAIMED consequence:** maintainers must review multiple unshipped algorithms and another compiler/import/watchdog subsystem to accept one WGS operator. Keeping device input text unchanged explains an experimental qualification strategy; it does not complete a final upstream reshape.

**Smallest fix (CLAIMED):** prune paths inactive across all six supported builds, remove unreachable helpers and their ABI aliases, make native boundaries syntactically coherent, and expose the fused operator in the existing MoE kernel namespace. Use shared JIT infrastructure with a justified bounded startup policy, or document an explicit maintained exception instead of treating the private loader as already accepted architecture. Preserve lossless scale alternatives, live fences, deterministic reduction and integrity checks. Issue and requalify a new artifact; preprocessor equivalence alone does not prove identical binaries or performance.

**Disposition:** BLOCKING for scored PR endorsement as a package. Merely renaming OKC_*, shortening attribution headers, replacing the alias list with a typed descriptor, and rewording historical comments are **later cleanup**, not independent scored blockers. OKC_* is not among the API's forbidden words.

## Separate notes

### Rules, precision and model preservation

**MEASURED independently:** checker self-test passes; the target is CLEAN against the saved API: **245,167 / 409,600 bytes**, **14 files**, longest added line **367 / 400**, allowed paths/suffixes, no forbidden prefix/word, rename, mode change or binary hunk. It applies with git apply --whitespace=error-all to a55ab7d5. serving/RULES.md's 720 KB is stale; I used the snapshot API's 409,600-byte ceiling. No live-rule freshness claim: this review used no network.

**MEASURED source findings:**

- Checkpoint allocation/loading names and shapes are unchanged. Packing permutes original NVFP4 codes and FP8 block-scale bytes; SC6 follows exact-byte-range checks (D:3884-3899,4011-4038). Both bank formats round-trip in CPU fixtures. One gate/up bank and one down bank represent different projections, not duplicate alternate layouts of a projection.
- Active builds force MRND=2 and DET=1 (D:595), use BF16 operands and FP32 WGMMA accumulation (D:2149-2154), retain stock's first completed-accumulator rounding (D:2110-2117), round gate/up before SiLU and its product to BF16 (D:2392-2404), and round completed down before norm multiplication (D:2421-2423). OKC_YBF=0 preserves stock's FP32 weighted norm intermediary (D:2379); final weighted output is BF16 (D:1088-1110). I found no active lower-than-stock activation boundary. Matching boundaries does not make accumulation orders or outputs identical.
- BF16 global-scale rounding and collapsing gate/up's global scale to the gate column (D:280-283,301-304) match **stock Marlin**, not a new reduction. The reference models the same points (D:4736-4756). This compares to stock NVFP4 Marlin execution, not exact full-precision model arithmetic.
- Eight route slots remain (D:4228-4230,4337-4341); nonlocal experts are masked per rank (D:3211-3217), not dropped globally. The model's reduction remains outside the local MoE result. Pre-expert norm precedes dispatch (D:4813-4814). Router computation/logits, attention, keys/window, FP8 KV, DFlash weights/algorithm, stopping policy and requested token count are untouched.
- Readable source is compiled at startup through load_inline; no submitted binary, compressed source, output cache, request-content recognition, judge I/O or network use was found. The visible compiler child is build plumbing. The kernel-file restriction on processes must not be misapplied as a blanket serving JIT ban.
- Apache provenance and retained third-party NOTICE/MIT text are present at D:21-88. This checks visible notices, not every remote upstream license.

PR/workload requirements remain unresolved as above. Agreement, exact 220-token completion and TTFT are **UNVERIFIED**, not mechanically passed rules.

### Final bounds and retained real-weight evidence

**MEASURED here:** comparison to v12 changes only D:4408 and the selftest blob-index header at D:4376; the only executable-source edit is the tuple. AST-reading the applied final tree gives:

- bias **0.06405495968386096**, hex **0x1.065e7e4fd20c6p-4**;
- excess **0.002690368899343709**, hex **0x1.60a1ccdfabb00p-9**.

They equal the Part A small_bounds.json values bit for bit, SHA256 **4282a3a6ce5fb149cd40d7f2555134d00d18da946ecf53f36270927b4a7b0089**, under h200/results/m0e_20261108T210612Z/raw_results/10_part_a/. Independently computing sqrt(N*D) gives the same floats. run_selftest rejects an uncalibrated tuple (D:4434-4435); the small tuple applies only to small output and main stays (0.130,0.00270) (D:4536-4544). Both comparisons are strict. No per-layer widening/clipping/adaptation occurs.

**MEASURED retained records, recomputed here:** Part B has **20/20 fast admissions**, **200/200** planted block-defect statistics beyond their respective bounds, maximum clean normalized statistic **0.6067051860**, weakest planted ratio **3.3805727168**, Q-expert/main on L17.r2. These agree with the supplied summary. This is one-H200 real-weight/synthetic-activation evidence with emulated EP metadata, not TP8/EP8 serving or a measured population fallback rate. The stated **13.9%** upper bound assumes independent items and does not guarantee most whole layers are fast on all ranks.

**MEASURED here:** prove_device_code.py on the final tree reports CUDA/C++ text, all supported define/name/flag/binding inputs and build-child source equal to the frozen predecessor; CUDA SHA256 **2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527**. This is compilation-input identity; no CUDA compile or binary comparison ran here. All 20 retained Part B items use SC6; generic LUT/PRMT device numerics are not newly covered by that run.

### Fallback, fail-closed scope and TP8/EP8

**MEASURED:** preparation builds/checks candidates while natives remain (D:225-262); only success installs fast state and deletes natives (D:4861-4866). Precondition/numeric/OOM rejection retains stock per layer. Build/load/deadline failure latches later layers stock (D:187-188,208-209,225-228); prior admitted layers remain fast. Detected post-kernel damage or torch.AcceleratorError aborts loading (D:180-185,256-262); a stuck startup call eventually exits (D:457-468). Plain RuntimeError CUDA failures are ordinary layer failures by explicit policy, not universally classified integrity errors.

The mixed check uses attempted/passed/failed state (D:218-223,247-255), with no retry after failure for that device/build pair. Update refusal is set **before** local admission (D:4856-4858,4895-4902), fixing the predecessor's mixed-rank issue under the homogeneous-node contract. Registered non-persistent banks and the replaced-bank check address the plain-object traversal issue (D:286-298,4331-4336). They do not implement offload/export/updates/refresh. After natives are discarded, an unexpected forward contract **raises**; there is no runtime Marlin fallback (D:4317-4341).

**CLAIMED from integration:** fast and stock ranks can coexist without a collective mismatch: each returns its normalized local expert sum, and the existing model all-reduces it at B:python/sglang/srt/models/muse_spark.py:753-760. Expert TP is refused (D:330-331), so no expert-TP partial is normalized early. This argument is not an eight-GPU run.

The self-test is **statistical** and cannot guarantee that it never admits an incorrect kernel. Nonfinite/zero-energy block results reject (D:4603-4627); mixed empty rows must be exactly zero (D:4633-4653). Balanced one-step errors, a localized larger error diluted over a block, defects shared with the reference, untested widths/routings, and corruption after startup can pass. Shared global-scale/rounding interpretation is not an independent oracle for itself. The accepted blind spots remain real; 200 caught controls do not eliminate them. I do not reopen the owner's accepted blind spots as a newly discovered arithmetic failure.

### Graph capture, widths, chunked prefill and DFlash

**MEASURED source/CPU:** forward uses metadata checks, conversions and shape-bounded output allocation without tensor-value host sync (D:4317-4373). JIT, inverse and FP64 references run at load. I exercised the **actual Python runner with a stub CUDA extension** for **1,029 widths**: all integers **0..1025**, plus **16383/16384/16385**, including unaligned int32 IDs. Every recorded launch had expected dtype/alignment, chunk size, small/main selection and correctly placed output views. This tests dispatch, not WGS arithmetic or real graph capture.

Zero tokens return empty output; others chunk at 384 with arbitrary tails (D:4348-4372). Production arithmetic checks cover empty T8/T40; isolation through T32 calls and T1024 split **384+384+256**; and once-per-pair T784 mixed **384+384+16**. The D:4522 “one launch” comment means one runner call, actually three main launches. Mixed checks exercise all slots but only zero to three local routes, not every occupancy up to eight. Offline width/routing/graph-soak scaffolding is not executed coverage.

**CLAIMED risk:** long prefill is the main TTFT uncertainty. Admitted layers use WGS for **all** widths and cannot choose stock for a large prefill after freeing natives. T16384 becomes **43 launches per layer**; repeated weight streaming can lose stock's large-GEMM reuse. The host handles this shape, but no stub test or real-weight smoke measures its performance. DFlash changes target-verify traffic and batch widths; it has not exercised this fast path in a live full model. A c16 check cannot certify c1/c4/c32, every nearby width or arbitrary prompt lengths.

Scratch is shared per device (D:4245-4280); overlap/pdmux modes that permit concurrent MoE forwards are refused (D:427-446). Sequential capture/replay is consistent with the contract. Multiple engines/arbitrary concurrent streams are not proven safe by three mode flags. Queued graph soaks and actual fast-path capture remain distinct from source identity and synchronized startup checks.

### Startup, memory and expected TTFT impact

**MEASURED retained receipts:** 01_warm/run/stage_warm.json records cumulative build checkpoints **67.7 s** and **131.9 s**. The loop starts its timer once (v12/box/m0e_probe.py:380-385), so total two-build time is **131.9 s**, not their sum; the second build increment is **64.2 s**. Across 20 Part B item JSONs, admission.seconds spans **0.54..4.08 s**, median **0.54 s**, total **14.34 s**. Peak allocated spans **3,281,207,296..4,822,666,240 bytes**; peak reserved spans **4,464,836,608..5,354,029,056 bytes**. These are isolated probe peaks, not extra memory over the resident full server. Concurrent whole-node cold builds were not measured.

**MEASURED source arithmetic:** SC6 banks total **880,803,840 bytes/layer**, generic **905,969,664 bytes/layer**. Registered buffers alias prepared tensors. Actual Python shared scratch is **164,685,344 bytes/device**, about **0.1534 GiB**; its padded-row capacity conservatively exceeds the CUDA minimum. Temporary inverse/FP64/repack allocations coexist with natives during admission. Sixty SC6 layers total **52,848,230,400 bank bytes**, before other model state; this is not incremental-versus-stock memory.

**CLAIMED projection:** median admission scaled to 60 layers gives **32.4 s**, or about **43.0 s** using the observed mean, plus first mixed check/cold operations/loading/compilation. With the retained roughly 132-second cold SC6 build, roughly three minutes of extra preparation is plausible, not a bound or full-server measurement. More scale families can require up to six builds; eight-rank compiler/cache contention can change this.

JIT and self-test precede readiness and graph capture. They should not be added directly to warm request TTFT; they consume startup/run-deadline budget. Request TTFT still depends on prefill and integration. Fallback can remove the intended speed gain without affecting correctness.

### Portability and later maintainer requests

**MEASURED:** guards require capability (9,0) and fewer than 160 SMs (D:308-318); launcher checks dynamic shared memory, cooperative occupancy and launch success (D:1290-1323). Shapes/dtypes/EP ownership/norm/mode are gated (D:327-445). This is an **sm_90a-only fast kernel**. Other GPUs/incompatible Muse setups retain stock by guard, and other model classes are not hooked. Optional backend import/build failures are protected. This is source-level guarded portability, not measured platform coverage.

**CLAIMED later requests:** document unsupported update/offload/export and single-lane lifetime; consider opt-in until end-to-end acceptance; replace OKC/M0d genealogy with algorithm names; retain useful protocol/rounding explanations while removing stale tuner prose; use a named ABI. I impose no new opt-in requirement against the owner's accepted default-on choice. Source guards alone are not other-GPU/model regression tests.

### Release gates remain separate

**MEASURED handoff discrepancy:** serving/m0e_final_20261108/STAGES.log says stages 1-3 are inherited. But serving/tools/STAGES.md:166-169 preserves **stage 3 only** under the finalizer exception and requires **stages 1 and 2 again on final bytes**. FINAL.md records final-byte CPU tests, not a final-byte H200 tiny run. Correct that inheritance statement and obtain the final-byte stage-2 result or explicit owner disposition under the written waiver/no-H200 rules. This is a release-record issue, not a measured numerical failure. This review adds CPU evidence; it does not run every packet test or stage 2.

Stage 4 is pending. Retained tiny was all-stock by design, and zero stock-self agreement made it explicitly not informative. The service's c16 check must supply its own exact-token, agreement, TTFT and speed verdict for these bytes. There is no such evidence here. Scoring additionally requires two different-vendor reviews and the owner's separate OK. This review waives no stage, authorizes no run, and certifies no unmeasured load.

## Verification and boundary

MEASURED here: target hash/size; checker self-test/CLEAN; clean base application; final delta/bit-exact bounds; CPU fixtures **89/89**; compilation-input identity; all-six-build inactive-line preprocessing; real Python dispatch with stub extension; raw Part B threshold recomputation. All completed successfully. No CUDA compiler, GPU, VM, okc, network, installs, Git mutation or delegated agent was used. No test expectation changed. The other final review stayed unread.

Managed session: **20261108T222035-m0e-final-sol-review-90bbd495033d**. Logs and scratch-copy test outputs are outside the repository. Additional short managed inspection/preprocessing jobs finished successfully. The sole repository write is this review; current claims were checked against the named current source/receipts. Session closure follows report readback and the final hash assertion.
