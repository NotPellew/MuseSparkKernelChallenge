CLEAN — no correctness, rules-compliance, frozen-selection, DFL memory-ordering, counter-reset, or forward-progress issue found in `problems/moe_w4a16/cand_r17_fe.py`.

Reviewed the exact file against `problems/moe_w4a16/cand_r15_f1.py`, including the round-10 handoffs and the prior F1 review. The candidate's MD5 is `a4dbc15894a59646189b0177d8dc222c` and its SHA256 is `5ee96165b21bcfc2905e74934fc225aa89e7acba85ed53dc1d16a66cb3448014`; the workdir and pinned H200 copies have the same MD5. The supplied judge result is check `0c5cbce7f30d48c7`, 1.796x, 5/5, content_hash MATCH, prepare 45.9 s. Its local profile confirms the a4 K1 actually ran at scored bs256 on H200.

This was an independent review: no `PRESUBMIT_*opus*` file was read, no `okc` command was run, and no existing source file was modified. Local execution used `dev/gpurun`, `.venv-judge/bin/python`, and CUDA 13.4.

## Issues

None. No severity/file:line/fix entries are required. The large-a4 runtime coverage limitation is explicit below; it is not presented as a source defect.

## Evidence

### Diff and frozen selection

- The diff adds DFL helpers and counters (`cand_r17_fe.py:75-110`, `:335-341`), K2 first-task and cross-task polls (`:753-758`, `:1180-1183`), K1 lazy flushes (`:1229-1240`), flush-table construction (`:1323-1333`), and K3 reset (`:1591-1592`). Host plumbing is at `:2270-2340`.
- Four DFL K1 variants and three DFL K2 variants are added at `:1985-1988` and `:1998-2000`. Buckets 8/16/32 use FL2, bucket 128 uses FL3, and buckets 256/512 select the adaptive KS2/RB2/NT8=4, 1-CTA/SM a4 K1 with DFL3 (`:2043-2052`). bs1 and bucket 1024 retain the board selections.
- `FEATURES` disables the unrelated optional machinery (`:1972`), `MVARIANTS` is empty (`:2012`), and `TUNE=False` (`:1968`, `:2663`). The sm_90 binary contains the expected 23 GEMM variants and two K3 forms, with no mega kernel.
- Runtime smem substitution (`:2324-2325`) and generic-scale selection (`:2318-2319`) use DFC=0 kernels. Those kernels take the ordinary `griddepcontrol.wait` path at `:1450`; they do not poll counters that their K1 never releases. K3 still receives `nrdy=32` when the original choice had DFL (`:2339`), so these paths also leave the counters zero.
- DF-off board fallback entries do not touch the counters. The compiled-out fused-combine path cannot bypass K3 in the frozen table. Chunks above 1024 tokens each execute the normal stream-ordered K1/K2/K3 sequence (`:2647-2654`).

### Counter accounting and forward progress

- `k1_need` uses the same token-count-dependent width and row-block-group count as K1 (`:335-341`, `:2281-2285`). DFL mode is 17, so the per-warp multiplier is off and each completed K1 task contributes one release.
- The flush-0 table covers tasks `0..t_first`; each later flush covers exactly one later task (`:1326-1332`). The last task is always included, short and zero-task CTAs are handled, and the tables fit the reserved shared area.
- An independent model audit checked six DFL configurations over 8,166 routing/task distributions and 36,594,496 simulated tasks. Releases exactly matched K2's required count in every case, including adaptive W1/W2/W4, zero-task CTAs, and one-/two-/four-hot-expert distributions.
- K1 executes `griddepcontrol.launch_dependents` before any early return (`:1294`), while K2/K3 have the PDL launch attribute (`:1712-1716`). [NVIDIA's PDL documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) states that a secondary grid can launch only after all primary blocks have launched and executed the trigger. Thus K2 cannot strand an unscheduled K1 producer. K1 never waits on K2, so correctness does not depend on opportunistic co-residency or a particular CTA/SM count. The a4 grid is one CTA/SM by table and resource limits.
- K3's reset follows its PDL wait (`:1591-1592`), after K2 has observed all required releases. The next call/chunk/replay starts K1 without the PDL attribute and therefore in normal stream order after K3. Captured replay tests below also checked `rdy == 0` after every replay.

### Release/acquire ordering and exact sm_90 SASS

I built the exact generated source with CUDA 13.4 for `compute_90/sm_90` and the candidate's optimization flags. Generated-source SHA256 was `a3dc26d0bd4479797b895f46227c937946605d6cfd300a4050be081ba5a4ddd0`. Resource usage matches the judge log, including the 219-register, zero-stack a4 K1.

- All four DFL K1 variants emit the required order: last dependent `STG` before the flush `BAR.SYNC`, then `MEMBAR.ALL.GPU`, then `REDG.E.ADD.S32.STRONG.GPU`. No dependent store occurs between the flush barrier and fence. This confirms `:1231-1238` at instruction level.
- All three DFL K2 variants have the acquire idiom `LDG.E.STRONG.GPU` plus `CCTL.IVALL`. First-task copies follow the first-task acquire, and next-task copies follow the cross-task acquire. There are zero direct dependent loads and zero dependent `.nc`/constant loads or `LDGSTS.CONSTANT`. The 15 `.nc` loads per K2 are weight-only reads of immutable prepared weights, not K1's intermediate output.
- K3's counter reset is an `STG` after `ACQBULK`. The release/acquire idioms also match [NVIDIA's PTX atomic ABI mappings](https://docs.nvidia.com/cuda/archive/13.1.2/ptx-writers-guide-to-interoperability/atomic-abi.html).
- The cp.async audit covered all 118 x-ring `LDS.128` instructions across the seven DFL variants: every one follows a per-thread `DEPBAR.LE SB0, 0x0` and the named CTA-group barrier. Audit result: 0 failures. This matches `cp_wait` before `named_bar` at `:761-764` and `:1189-1197`.
- K2 x L1 prefetch is forced off in DFL mode (`:2326-2327`). A same-expert poll elision is valid because the first acquire waits for all K1 tasks of that expert, not merely the current K2 tile.

### Fresh-input CUDA-graph replays

Every graph was captured once. Every replay copied in newly generated hidden states, top-k IDs, and top-k weights, read a 256 MiB cold-L2 buffer, replayed, synchronized, and ran `reference.check_implementation`. Counters were checked after every replay.

- Exact FE: **148/148 passed**, covering bs 1, 8, 16, 32, 33, 64, 128, 129, 200, 256, 257, 384, 512, 700, 1024, and 1100, plus skewed, one-/two-/four-hot-expert, and duplicate-expert cases. This includes the 1024+76 chunk tail at bs1100. `rdy` was zero after every replay.
- Forced-small a4, changing only the bucket selection to run FE's exact a4 variant where it fits sm_120: **85/85 passed** at bs8/24/32/33, including normal, skewed, hot, duplicate, and adaptive W1/W2/W4 cases. The launched pair was variant 10/21, with a4 smem 100608-101344 bytes. `rdy` was zero every time.
- Generic-scale fallback, forced by a valid negative E4M3 scale so `sf_fast=False`: **21/21 passed** at bs8/16/32/128/256, including skewed and hot-two cases. `rdy` was zero every time.
- Combined total: **254/254 fresh-input, cold-L2, reference-checked graph replays passed**.

### Slow-producer and NaN-poison checks

- The instrumented slow-producer derivative, using the same DF==2 release/poll mechanism, had **0/5 poisoned runs at every size**: bs1, 2, 3, 8, 16, 33, 130, and 257.
- The no-poll negative control detected poison in **5/5 runs at both bs16 and bs130**, proving the test catches premature K2 reads.
- Exact FE K1/K2 with NaN-poisoned intermediate storage had **0/5 poisoned runs at every size**: bs8, 16, 32, 33, 64, 128, 129, 200, 256, 257, 384, and 512. Large a4 selections ran fallback3 locally, as noted below.
- Forced-small a4 K1/K2 also had **0/5 poisoned runs at bs8, 24, 32, and 33**.

### Compute sanitizers

All runs used the hot/duplicate-capable driver and checked finite output and zero counters after each case.

- Exact FE racecheck, 13 cases: **0 hazards, 0 errors, 0 warnings**.
- Forced-a4 racecheck, 9 cases: **0 hazards, 0 errors, 0 warnings**.
- Exact FE synccheck, 13 cases: **0 errors**.
- Forced-a4 synccheck, 9 cases: **0 errors**.
- Exact FE memcheck, 22 cases covering every requested size plus stress routes: **0 errors**.
- Forced-a4 memcheck, 9 normal/hot/duplicate/adaptive cases: **0 errors**.

### Precision and rules compliance

- The diff does not change the previously reviewed lossless NVFP4 repack. The a4 path dequantizes inside K1 only; it does not create a wider persistent weight copy. The live fused post-norm weight remains BF16 at `:2455` and is converted for arithmetic in-kernel.
- `kernel_fn` branches only on shape/config/state, allocates fresh inter/y/out by shape, and reads current inputs. It has no host synchronization, input-value-dependent host branch, output cache, or replayed result. Synchronizations in the file are prepare-time checks only.
- There is no timing patch, harness or reference import, network access, or process creation in the timed path. Native extension construction is through `load_inline` as required.

## Runtime coverage limitation (informational, not a defect)

The local sm_120 device has 101376 bytes of opt-in shared memory per block. The a4 K1 exceeds that at bs >= 40, so exact-file bucket 256/512 selections at bs200, 256, 257, 384, 512, and 700, including their large stress-route cases, ran fallback3 locally. Consequently, local tests do **not** execute large-shape a4 addressing/occupancy, and local sanitizers do **not** cover large-shape a4 execution.

Forced-small tests execute the same a4 kernel variant and cover its adaptive control flow, synchronization, and counter protocol, but they do not replace an H200 run at those larger shapes. The supplied H200 judge result/profile covers scored bs256 and the prepare-time H200 paths without fallback; I did not independently execute H200 bs512 or the large nearby a4 shapes. If an H200 is available, the remaining useful validation is judge-like replay and racecheck/synccheck/memcheck there for buckets 256/512 and nearby large/hot routings. No source change is indicated by the local evidence.
