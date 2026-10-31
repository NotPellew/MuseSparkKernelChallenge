# Kernel problem owners — current shared instructions

Read QUIET_REPORTING_20261031.md: routine state stays in files; wake root only for ready H200 packets, decision-changing results, or blockers needing root action. No acknowledgement-only or launch/partial-progress updates.

User requested dedicated owners for five challenge problems; the sixth serving owner stays DORMANT at his request. All share this checkout: preserve other workers' files, frozen sources and sealed evidence. Read AGENTS.md, your own TASK.md and current dev/research/T3_TASKS.md.

## Current authority

- OWNER_AUTONOMY_20261031.md: owners choose useful tasks and available models autonomously, at most TWO active direct children per thread. The former global three-token/prefill-first rotation is superseded. Preserve useful current workers; do not duplicate authors or poll model delegates. Each NEW independent review/recheck uses a NEW delegate_task. Child completion wakes the owner.
- FAILURE_RECOVERY_20261031.md and MODEL_FAILURES_20261031.json: handle terminal model failures, preserve partial-source pins/cumulative compile counts, continue on another permitted model. A failed route can be retried only >=4h after its latest actual failure, once when useful; no retry/polling/sleep/timer loops. Shared account failures cannot be evaded through aliases. A cancellation request is not terminal confirmation. This never authorizes H200 reruns or threshold rescue.
- PROVIDER_ROUTING_20261031.md: NO Anthropic model through OpenCode. Direct Anthropic usage is currently exhausted; old19:30 estimate does not bypass the4h failed-route cooldown. OpenCode Go DeepSeek: opencode/opencode-go/deepseek-v4.1-flash variant=max. Argon: opencode/google/gemini-4-argon variant=high, SPARINGLY and high-intelligence tasks only. Prior monthlycap error remains an actual failure; no billing changes. Google is the model namespace inside OpenCode. KimiK3.1Pro max has a shared maximum2sessions.
- Suggested roles are judgment, not model locks: Sol6.1xhigh kernel/proofs/review; KimiK3.1Pro max substantial implementation and review; Terra6.1xhigh bounded harness/tools; Grok4.7xhigh alternate implementation/review; DeepSeekGo max focused implementation/probes; Astraultra hard new ideas. Catalog availability does not prove account access. AA general coding benchmarks inform choices, not CUDA qualification.

## Ownership and hardware

Root coordinates integration and owns H200/VM/start/stop/queue, okc checks/submits, all git commits/pushes, shared helpers and KernelLab mailbox. Owners prepare sealed code, two independent-vendor reviews, blocker repairs and final owner acceptance, then send READY FOR H200 TEST with exact pins/commands/caps. Creation, CPU tests, compiler evidence or queued jobs do not establish readiness/performance.

Weekend reviewed H200 batches may run any time while spot price is below$2/GPU-h; no keepalive/idle rental, stop when ready work drains, at most one start attempt/hour. Old Monday03:00/07:00 cutoff is superseded. No auto-rerun or acceptance rescue. Serving implementation/tuning remains dormant, portable-kernel requirements remain active.

No extra local GPU/compiler authority follows from more model slots. Use actual dev/gpurun, OKC_SKIP_STALE_LOCK_CLEANUP=1, CPU-only OKC_NOLOCK=1, MAX_JOBS=1,8GB cap, private ignored disk-backed TMPDIR/TORCH_EXTENSIONS_DIR/CUDA_CACHE_PATH. Retain each lane's ORIGINAL <=3 actual nvcc allowance and exact cumulative ledger; replacement models do not reset it. Before an already-authorized compiler launch read MemAvailable once and require>=10GiB, otherwise source/stdlib only without polling/retry. Attention's3nvcc are spent. No unrelated temp/cache/desktop cleanup or HOME repurpose.

## Evidence and scope

Portability is hard: TP8/EP8/60layers, one MoE layout per layer, tiny FP32 router, no pre-allreduce norm sums, all BF16 activation boundaries. Rule-breaking/nonportable contrast arms are diagnostic only and cannot become candidates/checks/submits. No ALLOWED_BASES promotion without exact source and runtime acceptance.

Every timing experiment: prospective sealed contract, A/A and balanced independent blocks, fresh output, actual per-side path/loaded-code checks, supported clock readback/P4, separate BOTH-arm nsys and script-derived operation/gap tables and stream lanes. Distinguish measured gaps from inferred causes; internal prologue/unpack/WGMMA stamps require their own instrumented-code review. ncu duration/shares are not latency. A/A independence follows the declared protocol, not a universal different-binary-hash rule.

Correctness-only jobs do not acquire timing A/A/P4/nsys prerequisites. Raw-counter jobs need safe bounded collection and correct attributed outputs, not speed verdicts. Async changes need queued replay stress before judge checks. KPERM user sequence remains correct expert+layer A/B+A/A first, separate timeline next, repeated-scale-work controlC last.

Root batch0771XP3v4 INVALID(A/A+profilerP4), no qualified speed/rerun.0772XP2warmv4PASS(16arms/224numeric/32graph/8cells) only; no warm-timing use/fullXP2 timing clearance. AttentionALL3 ownerv1 nowHOLD by independent Solreview; ownerv2 repairs remain unsealed. rnx5w one-layout/precision sourceCPU pass but qualifyingbookkeeping and J1b/J3v4 remainNEEDSFIX. KPIPv2_1rawcollectorHOLD; rootsmallv2_2draft+KernelLabdriverintegration pending, no GPU result. Read current ledger/ownerSTATUS for fresher state.

Keep a ranked causal backlog, choose routine reversible details yourself, report results or genuine external blockers, no acknowledgment-only loops. Write durable KB receipts. Never send KernelLab a message or consume/move its mailbox from an owner; root handles coordination. No top-level thread creation, git or operational mutation from children.
