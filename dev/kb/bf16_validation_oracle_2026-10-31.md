# BF16 independent first-H200 acceptance design — 2026-10-31

Artifact: `dev/research/problem_owners_2026-10-31/bf16/validation_design_v1/README.md` and `closure.json`.

- New lightweight stdlib work, independent of moving Sonnet `prepared_v1/`. No builder edits/imports/polling, old suite rerun, torch/CUDA/compiler/GPU or operational action.
- Author-tested 67 new consistency/mutation checks plus four real CLI rejection cases PASS. Production CLI has no fixture acceptance mode and never calls schema consistency H200 qualification.
- Added actual plan/format/image/payload, graph node/launch geometry/dynamic shape, scratch generation/context/plan/lifetime, actual-profile-vs-clean and input/weight identities. Self-reported JSON is not authenticated: trusted driver-module/graph/trace collectors remain a real binding dependency.
- Address-alias proof distinguishes process boot/PID/start/context namespaces; equal virtual addresses in distinct processes are not a collision. Partial overlapping ranges during concurrent execution in one namespace are rejected; serialized reuse is a positive control.
- Tiny-o primary matrix: raw MMA A0 versus raw SIMT B0 at identical declared layout; otherwise consumer-only claim HOLD. A compressed legacy board versus raw SIMT is combined consumer/format/sidecar evidence, not a consumer-only test. Sidecar-only I2 remains separate; I0-I4 builder plan preserved.
- Scripted minimum o1 bytes: raw 16,795,648 B; stated c12 geometry 12,582,912 B payload +524,288 B sidecar +18,432 B x/y. Counts/floors are theoretical minimum bytes, not measured traffic/time. FP32 SIMT does not get the BF16 TC FLOP ceiling.
- Prospective six-block/all-order pilot and separate profile design fixed in JSON; full budget and actual code/image/collector bindings UNBOUND. Includes precise no-rescue/coverage/stress requirements; not a release or a formal non-inferiority choice. Profile union/gap oracle preserves unattributed waits; NCU/profiling shares never become clean timing.
- Latest autonomy supersedes prefill-first/root-token review pause: at most two direct children, no reviewing moving code, new task per review/recheck, two independent vendors and final owner review before root readiness. No compiler/GPU authority extended; root alone releases H200.
