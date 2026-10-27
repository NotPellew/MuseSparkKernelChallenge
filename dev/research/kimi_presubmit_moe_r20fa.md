NEEDS FIX

## Issues by severity

1. **Medium — bs 65–90 unexpectedly take the new wsk path instead of the intended r19 board path.**
   `DEFAULTS` has no 64 bucket (`problems/moe_w4a16/r20/cand_r20_fa.py:2061-2072`), and `_bucket` chooses the nearest bucket in log space (`:3511-3512`). Consequently bs 65–90 map to bucket 128. The wsk dispatch guard at `:5057-5060` has only an upper-bound check, so all of bs 65–90 activate Fh whenever prepare enabled bucket 128. This contradicts the required/intended T < 91 board fallback. It also escapes prepare's bucket-128 self-tests, which use only bs 91, 128, and 180 (`:4988-4994`), and there are no H200 Fh timings for bs 65–90. The scored bs 128/256 cases are unaffected. Add a lower-bound guard (for example `WS_MINBS = {128: 91, 256: 182}` and check it in `_run_chunk`), then rerun the exact-file gates and judge check. Do not change `_bucket`, which is shared with the board paths.

   Local correctness does not reveal this routing/performance problem: I explicitly exercised the region and got 56/56 passing fresh-input graph replays plus 20/20 non-poisoned slow-CTA calls, with rdy zero throughout. Thus this is not a demonstrated numerical bug; it is an unintended, unvalidated route that can regress nearby-shape performance.

No high-severity correctness, deadlock, precision, or sanitizer issue was found in the scored path.

## Evidence

### Provenance and scope

- Candidate MD5 is `82ac212a7957477d25e5d58366277596`; board MD5 is `7e0bf974e0e6c79fbde194302c82d191`.
- An in-memory reconstruction from r19_fc + the two freeze fixes + `r20/wsk_post.py` + `r20/table_fa_post.py` + the variant-freeze tail is byte-identical to the candidate. The candidate's wsk block is also exactly `wsk_post.py`.
- The only active variant is Fh: `(NC=4, KS=1, KPS=4, S=4, NT=32, RW=1, EP=0, GT=2)`. `WS_TABLE` contains only buckets 128 and 256. Other buckets retain r19_fc/mkw behavior.
- The supplied exact-file judge result is consistent with `r20/profiles/cand_r20_fa.e197b55008564161.txt`: 5/5, 2.002545x [1.972507, 2.032583], bs 128 = 204.56 us and bs 256 = 268.07 us. No `okc` command was run in this review.

### (a) Forward progress of the fused in-grid poll

- Fh is a plain launch with 640 threads, one CTA/SM, and grid = the device's SM count (`wsk_post.py:910-953, 1138-1144`). The judge prepare log reports occupancy 1; H200 therefore launches 132 CTAs, one wave. The local sm_90a build has 88 registers, no spill, and also fits one CTA/SM (the judge's build reports 66 registers, also no spill).
- Prepare computes occupancy for every runnable batch size and only enables a bucket when occupancy covers its required upper size (`cand_r20_fa.py:4951-4962, 4990-4992`). The dispatch upper guard prevents launching at an uncovered size. The `max(1, occupancy)` in `_wsk_grid` therefore cannot mask an occupancy-zero active case.
- Every resident CTA performs its K1 tasks before its K2 tasks. A K2 poll can depend on another CTA's K1 release, but not on a nonresident CTA: with grid <= SMs * occupancy, every CTA is or becomes resident. A slow CTA only delays its own already-resident work. The PDL combine cannot introduce an earlier wave: all fused CTAs execute `griddepcontrol.launch_dependents` at entry, and the combine's `griddepcontrol.wait` precedes its y reads and rdy reset.
- Before a potentially blocking K2 poll, each x warp flushes all already-issued cp.async groups and full-barrier arrivals (`wsk_post.py:395-401, 425-430`). This lets the CTA's own K1 consumers drain and release. Fh's `XP=2 <= S-2=2` also satisfies the ring's no-cycle bound (`:320-324`).
- Graph replay preserves the same plain launch/grid and reruns barrier initialization and combine reset. Fresh-input graph replays and delayed-CTA tests are below; no hang, trap, or stale counter occurred.

### (b) mbarrier protocol

- Thread 0 initializes all 20 barriers, executes `fence.mbarrier_init.release.cluster`, and `build_routing` ends in `__syncthreads` before role dispatch (`wsk_post.py:810-829`).
- For Fh, each stage's expected tx is `NC * RW * KPS * 2304 = 36,864 B`. Four producer lanes each issue one 9,216-B contiguous TMA copy, exactly matching that count. Source and destination are 16-B aligned; KPS=4 divides the 64 k64 steps, so there is no weight/K tail. Token tails are not tx-counted: invalid x rows simply are not copied, and their output columns are never stored.
- `full[s]` has three arrivals: one weight-producer `arrive.expect_tx` plus one arrival from each of two x warps. `empty[s]` has 16 arrivals, one lane-0 arrival per consumer warp (`:812-814`). A consumer releases the preceding stage only after the next stage's first `wgmma.wait_group<1>`, and releases the task's last stage after `wait_group<0>` (`:542-545, 592-600`). Thus both generic LDS weights and async-proxy x reads are complete before reuse.
- Stage slot/parity cursors advance continuously across tasks and the K1 -> K2 transition in all three producer/consumer roles. Kernel launch reinitializes phase zero on every graph replay; there is no host-side parity state.
- The proxy fence is on the correct side: x arrives through cp.async/generic-proxy writes, so each x warp does `cp.async.wait_group`, `fence.proxy.async.shared::cta`, warp sync, then its full arrival (`:445-453`). wgmma reads B from smem through the async proxy. A is in registers and instead uses `wgmma.fence` plus register-lifetime barriers. Weight TMA completion is tracked by the same full mbarrier; no extra TMA-to-consumer proxy fence is required.
- The done ring used for K1 releases has 512 arrivals (RG=4 consumer warpgroups * 128 threads); dfree has one release-warp arrival. Its four-slot backpressure and parity are independent of the stage ring (`:668-674, 846-858`).

### (c) rdy release, acquire, and reset

- Each K1 task releases exactly once after all 512 consumer threads' inter stores. K2's need is `ceil(cnt/32) * 32`, exactly the number of W13 tasks for that expert (`:425-430, 934-939`). The first phase-B task of each expert always acquires; skipping later polls for the same expert is valid because that acquire waited for all of the expert's K1 tasks.
- The ordering is inter STG -> done arrive/wait -> `fence.acq_rel.gpu` -> relaxed REDG. The acquire side uses an initial acquire, relaxed polling, and a final acquire before any inter cp.async (`:40-59, 668-674, 851-857`).
- The PDL combine always runs with `nrdy=32` on F and resets all 32 counters after the whole fused grid (`:1202-1211`; board `moe_combine` at candidate `:1606-1608`). No-local calls still run combine and return zero. Prepare failures and host-recoverable `_run_chunk` exceptions also zero rdy; runtime launch errors are re-raised, not silently routed to a partially completed fallback (`:5062-5069`).
- The exact-source sm_90a SASS audit passed A/B/C. It found all inter stores before done, done-success before MEMBAR.ALL.GPU before REDG, and acquire before every phase-B LDGSTS (A1 is justified because expert ids are nonnegative and `pe` starts at -1). All seven applicable SASS mutation controls detected their mutation. Logs: `/tmp/kimi_r20fa_sass.log` and `/tmp/kimi_r20fa_sass_selftest.log`.
- Slow-CTA poison testing: 0/132 poisoned across the base, nearby, and low-edge sets, with rdy zero after every call. The understated-need control poisoned 12/64, so that test is non-vacuous.

### (d) Losslessness and precision

- `ws_w13` and `ws_w2` are uint8 tensors. Each 2,304-B block contains exactly 2,048 B of NVFP4 codes and 256 B of E4M3 scales for 64 rows * k64. The new copy is only a permutation of r19's lossless mkw copy (including its pre-existing zero-scale canonicalization), not a wider-precision weight representation. TMA streams those exact packed bytes.
- Persistent added storage is `32 * (128 + 64) * 64 * 2304 = 905,969,664 B = 864 MiB` (906 MB decimal). The judge's wsk build+prepare took 44.5 s; together with the logged r19 and mkw prepare stages this is about 147 s, below the 300-s limit. The exact judge prepare completed successfully with the added allocation.
- Activations and inter remain BF16, wgmma/mma accumulators and y are FP32, and combine forms `1 + post_norm_w` in FP32 before producing BF16. Routing deduplicates repeated experts per token by first slot, and combine credits all corresponding gate weights, matching reference.py.
- Local reference errors were about 2.55e-3 overall (worst rows about 2.8e-3), comfortably below the 1.5e-2 global and 7.5e-2 row bounds. wsk vs r19 was at most about 5.2e-4 in the exercised cases. The exact H200 judge run passed all five correctness tests.

### (e) Routing, fallbacks, and dispatch coverage

- bs 1–64 and out-of-table buckets use their unchanged r19_fc paths. bs 91–362 select Fh when prepare enables the two entries. The upper edge is not capped by the self-test endpoint: `ws_mx` is the hardware occupancy maximum, and Fh's smem at bs 362 is about 219.8 KiB, so bs 181/361/362 remain runnable and were exercised.
- The exception is the blocker above: bs 65–90 also select Fh, contrary to the T < 91 requirement and without prepare/H200 performance validation for Fh in that interval.
- Late build (injected after 45 s), repack, and per-bucket self-test failures all returned correct r19 outputs at bs 1, 8, 16, 33, 128, and 257, left `state['ws']` empty, and left rdy zero. Per-bucket self-test failure falls back independently; a global wsk prepare failure disables wsk.

### (f) Local RTX 5070 Ti execution and sanitizers

The local file was `r20/rev/fa_twin.py`, verified to have the frozen candidate as an exact prefix plus only `MKW_LOCAL_S=4`, `WSK_LOCAL_S=3`, and `WSK_LOCAL_KPS=1`. It is necessarily a twin, not the exact H200 binary: sm_120 emulates wgmma with mma.sync, and the smaller S3/KPS1 ring has XP=1 rather than Fh's S4/KPS4/XP=2. Exact-source sm_90a SASS and the reported real-H200 checks are therefore separate evidence, not claims made from the twin.

- Full `r20/rev/gate_frozen.sh`: **ALL_SECTIONS_OK** (`/tmp/kimi_r20fa_gate.log`).
  - 60/60 eager cases, each with three fresh-input graph replays, passed against reference and r19; rdy zero.
  - 20 judged-style shapes * six cold-L2 fresh-input replays = 120/120 passed, rdy zero after every replay.
  - Base poison: 0/64 real; control detected 12/64.
  - All three late-failure sections passed.
  - Baseline memcheck and synccheck each reported zero errors over six fused-driver items.
- Additional nearby replay set: 16 shapes * eight = 128/128 passed, including bs 90/96/180/181/182/192/257/300/360/361/362 and hot4/all8/duplicate routes, rdy zero after every replay. Additional slow-CTA poison was 0/48.
- Explicit low-edge set: seven shapes * eight = 56/56 passed and slow-CTA poison was 0/20. In total this review checked 484 fresh-input graph replays and 132 real slow-CTA calls successfully.
- Larger-shape sanitizer runs covered bs 90, 128, 180, 181, 182, 256, 257, 300, 360, and 361. Both memcheck and synccheck reported `ERROR SUMMARY: 0 errors` over ten items each, with every output finite and rdy zero (reference for these sizes was checked outside the sanitizer). Logs: `/tmp/kimi_r20fa_memcheck_nearby2.log` and `/tmp/kimi_r20fa_synccheck_nearby2.log`.
- Positive controls at bs 128, normal and skewed: the deliberate early-empty-release build (`WSK_CTRL=1`) produced relative errors 0.8867 and 0.5927 under memcheck, so the functional driver rejected both cases (the sanitizer itself still reported zero invalid-memory errors). Under synccheck that mutation happened to remain benign, and the early-x-arrival build (`WSK_CTRL=2`) passed under both tools with zero sanitizer errors. These non-detections are recorded as tool/protocol blind spots, not as evidence that the mutations are safe or that synccheck can vouch for the mbarrier protocol.
- The author reports exact-config H200 memcheck at bs 128/181 and 256/361 and synccheck at bs 128–361 with zero errors (jobs 0077/0078/0079). Racecheck remains non-probative for this mbarrier protocol; no racecheck claim is used here.
