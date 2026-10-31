# LATEST: autonomous failure recovery, four-hour model cooldown

Read FAILURE_RECOVERY_20261031.md first. Switch failed tasks to other permitted models autonomously; failed-model retry no sooner than4h since latest actual failure, no polling/retry loops or hardware reruns. OpenCodeAnthropic ban remains. Old19:30Anthropicestimate cannot bypass4hcrossover. Max2children/thread and resource/review rules remain.

# LATEST PROVIDER RESTRICTION

Read PROVIDER_ROUTING_20261031.md first: NO Anthropic models in OpenCode; cancel existing affected children through their parent. Direct Claude remains allowed. Prior OpenCode-Anthropic recommendations are superseded.

# Current owner autonomy — 2026-10-31 18:02:15 UTC

Latest direct Yannic instruction: "Children can pick tasks and use any models avaliable as they see most usefull, max 2 children per thread". He then required checking https://artificialanalysis.ai/ first. Root checked its model overview, coding-agent index, comparisons and methodology before issuing this policy.

## Effective immediately

- Each active problem owner autonomously chooses useful tasks and available models, and may run up to TWO active direct children. No routine root-token or model-choice approval is needed. This supersedes root's three-background-token queue, prefill-first rotation, automatic pause before reviews, and fixed Sonnet-per-idea / Kimi+Sol-only assignments. Platform-enforced capacity still applies: a capacity failure is not permission to bypass it or restart existing work. Serving remains dormant.
- Preserve useful existing builders; don't cancel/restart merely to change models. Each of the promised ideas stays in the backlog and gets real preparation or an explicit evidence-backed blocker. Owners choose whether their second slot best serves another implementation, proofs, research or a NEW independent review of sealed ready work.
- Parent owners remain responsible for integration, exact source pins, independent reviews, fixing blockers, final owner review and READY FOR H200 TEST handoff. Model choice does not relax correctness, portability, evidence or run-readiness. For release/adoption preserve two independent vendors and prevent author self-review. New delegate review/recheck = NEW delegate_task, never waking an old reviewer.
- Choose models using task-specific capability, practical reliability and availability. Artificial Analysis Coding Agent Index v2.0 combines FrontierCode v1.1, Terminal-Bench4.0 and SWE-Atlas-QnA-AA; its methodology reports agent variants and settings, not a universal model ranking or a CUDA-specific capability test. Inspect per-task fit rather than treating the headline as decisive. No exact unexposed chart score is assumed. Sources: https://artificialanalysis.ai/agents/coding-agents and https://artificialanalysis.ai/methodology/coding-agents-benchmarking .
- Verify selected provider/model/options through the T3 catalog; unavailable means report/queue, no invented model id. Current verified additions: grok/grok-4.7 reasoningEffort=xhigh; acpRegistry_kimi_cli/kimi-code/k3.1-pro thinking=max. Other previously verified models remain options. Existing max2Kimi sessions globally remains; coordinate occupied sessions through root/owner ledger before a third. No new top-level threads or uncontrolled recursive child trees; direct children do their assigned work unless their brief explicitly grants delegation within capacity.
- Model parallelism adds no local compiler/GPU authority. All existing CPU compile counts, memory gates, private ignored disk caches and actual dev/gpurun+OKC_SKIP_STALE_LOCK_CLEANUP=1 requirements persist. Do not run heavy compiles concurrently merely because model slots are free. No additional local GPU permission. Root alone operates H200/VM/queue/okc/git/shared helpers; bounded, sealed, independently reviewed jobs are handed to root.

## Immediate owner choices

- Prefill may START its I0-I5 builder now using the most useful available model; the former wait-for-token is revoked. A second child may tackle a disjoint prerequisite or later exact-code review. Existing <=3 CPU cross-compile allowance is conditional, unused-only and not increased; no GPU.
- Decode may resume queued S-B as its second child alongside S-A, using the model it judges most useful and preserving all RPLACE/SMALLT v2 requirements. Treat the queued brief's old model lock, GPU allowance and wait-for-root-token as superseded by this policy/resource guards. No additional compile allowance is created. S-A continues without polling.
- MoE and BF16 may use their second child for a distinct useful task while current builders run. A review must wait for exact sealed code; do not review a moving target or duplicate builder ownership.
- Attention may delegate up to2disjoint tasks/reviews as useful while finishing its three ideas. Its3nvcc allowance is fully spent. Root/shared XP2 releases remain untouched.
- Root may dispatch up to2fresh independent release reviews of existing sealed packages (canonical KPIPv2_1 and rnx5w/J1b/J3v4) as its own children, subject to actual tool capacity, preserving author independence and Kimi/session constraints.

## MoE validation receipt

Root read validation_design_v1/README.md and closure.json; manifest digest verified283b3b000bd3033f88735dba387a54d9. Counts/model mutation results are author-reported CPU evidence; no prepared-arm/GPU qualification or new review clearance. Its exact endpoint/oracle work can be bound to sealed code in the owner's next chosen task.
