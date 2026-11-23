# BF16 real tiny-o source deliverable — prepared_v2

Recorded at 2026-10-31T19:17:00.404830+00:00 UTC. Authority: SOURCE_ONLY_QUARANTINE_ALLOCATION.md.

Actual complete raw-row-major BF16 tiny-o SIMT and matched raw MMA control are
sealed in prepared_v2/. Native launch uses and reports the same actual function
pointer and checks expected pointer/context before launch. The Python wrapper
owns private lossless W and preallocated output, has immutable plan/source/layout
pins and allocation/JIT/I/O-free kernel_fn. B is primary only at aligned m1;
adjacent m2/7/8/9 and disabled/unaligned cases explicitly use the MMA control.
No global scratch/counters, TMA, async barrier, cluster or finalizer. This is an
isolated diagnostic source, not a complete submission or the compressed board arm.

Manifest MD5 a88b5b4597221836d0a2fd8405d9173e; SHA256
079ddcd9c525edc5c1a399851ccd8d09970b21424ae46aef34dedc8db755247b,
16/16 payloads verified, 68,724 payload bytes. Detached seal SHA256
652870bf7f2aca604817d4cd16fb87fb056e7fc4a89d3de59fc387c76647ef14.
Source bundle SHA256 2ce16cb049210bc15a9cf130a0a98141d81cafd9fca9c7959254dde64482a6c0.
Real source/plan/layout hashes are bound; real image/payload hashes remain null.

Evidence:34 actual Python prepare/dispatch cases (12 valid,22 invalid), source
expressions checked against independent PTX/dense coordinates, eight small
16x1024 dense-vs-interpreted-schedule cases,169 BF16 raw pair patterns. PASS
at source/stdlib scope, not CUDA syntax or GPU accuracy. Two initial development
runs caught a fictional allocator overlap; fixed fixture then final checks PASS.
Scripted source-requested bytes A17,842,176/B18,890,752 (+1,048,576 x bytes),
with16,777,216 weight bytes in both. These are not measured HBM or times.
All I0-I4 remain in IDEAS.json; I2/I3/I4 are not silently marked complete.

Grok v3 oracle review completed SCOPED PASS. Report SHA256
bb73ad0e3f7a3251563dfd250bd8a56cc4bd0fd09cb5d4c7ec9c6685a5ecc44e;
review inventory a3307fd4d51a02a0efabe13ba09a011410f009855c3e8f1204f6ce0372452b0f
verified213/213 (one KB entry resolves from repo root), target139/139 unchanged.
No checker fix required. This is one-block synthetic consistency clearance only,
not a kernel, collector, budget, official accuracy or H200 gate.

That real completion freed the second slot. NEW blind Sol6.1 xhigh exact-source
review runs readonly, with a different author agent and no inherited history:
<t3-thread://v2/e7d8d10c-3f81-4a42-9700-12b30e5d3299/thread:delegated-task:command%3Amcp%3A41b946ed-6149-43b1-8cab-1a3f3a099513%3Adelegate-task%3Abf16-tiny-o-v2-sol-source-review-20261031-v1>
It writes prepared_v2_sol_source_review_v1/. KimiCLI independent vendor leg still
needs global max2 session coordination; final owner review follows. No new child
beyond max2: the old cancel_requested author is conservatively counted. Ending
owner turn per async next, no polling.

Original prepared_v1/caches/ledger untouched. Cancellation not observed terminal.
Zero native compiler/GPU/large tensor/H200/SSH/okc/git/shared-helper operations.
Original compile cap3 preserved; last-known actual nvcc1 is not final; no remaining2
assumed or authorized. Terra incomplete artifact delivery is explicitly NOT a
provider-access failure. Cooldowns/bans, selective Argon and Opus-for-decode
preferences persist. New source does not imply old author termination.

H200 HOLD: compile/SASS/spills, actual device correctness, trusted loaded-image/
graph/profile collectors, full numeric stage budget, exact independent vendor
reviews/final owner review and root release remain unbound. The draft gives
concrete callable/module wiring without claiming a ready runnable job.
