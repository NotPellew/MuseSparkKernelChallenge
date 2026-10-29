# c1b feed/structure desk study (Kimi, 2026-10-29)

Scope: desk only; no GPU/box/okc/git writes. Base is `problems/moe_w4a16/unitready/cand_push_c1b.py` (md5 `832a2eae`). This study did not read `dev/research/moe_round2/design_opus1.md`.

**Labels.** **MEASURED** means read directly from the cited result file; **DERIVED** means arithmetic on cited measurements or source facts; **ESTIMATE** means a model/forecast, not a measurement. All microseconds below are dirty-flush H200-box microseconds unless explicitly called judge times. Both the feed probe and the 0564 stamps used `flush.add_`, so their absolute times share the dirty-L2 caveat (`dev/kb/infra.md:302-307`); only a read-only flush matches the judge.

## Bottom line

- **DERIVED:** the bs1/8/16 feed gaps are **5.71 / 7.57 / 8.79 us**, but they are not pure routing/barrier costs. V2 still consumes every weight unit and runs the red/epilogue handoff; V3 does not. The measured B-completion skew plus grid-barrier region accounts for **2.21 / 3.66 / 3.92 us** of those gaps. The remaining **3.50 / 3.90 / 4.87 us** is a bundle of startup, full-unit shared-memory reads, per-unit handoff, doneA waits, and in-stream epilogues. Existing stamps do not split that bundle more finely.
- **DERIVED:** routing itself is off the small-build critical path: route ends at **2.24 / 2.27 / 2.66 us**, while FAST1's first weight/MMA lands at **4.00 / 3.90 / 4.40 us** (`problems/moe_w4a16/holes/results/stx_c1b_0564.log:6,8,10`; FAST1 source `cand_push_c1b.py:3478-3584`). Deleting route is therefore not a candidate.
- **Recommendation:** test a **4-compute-warp / 4-epilogue-warp** small-build redesign first, then the already-present but untested **WSB=0 + WSRF=1** asynchronous release configuration. For WGS, test **PIPE4**, not another final-pass rewrite. I do not see a third small-batch candidate with enough evidence to justify building it.

## 1. What V2f - V3 contains at bs1-16

### 1.1 Feed measurements and arithmetic

The table uses the same difference-of-arm-medians convention as the prompt. p1/p2 are two fresh processes.

| bs | V2f medians, p1/p2 (MEASURED) | V3 medians, p1/p2 (MEASURED) | structure = V2f - V3 (DERIVED) | math = V1 - V2 (DERIVED) | final = V2 - V2f (DERIVED) |
|---|---|---|---|---|---|
| 1 | 36.672 / 36.768 | 30.992 / 31.024 | 5.680 / 5.744; mean **5.712** | **0.784** | **0.568** |
| 8 | 50.064 / 50.080 | 42.432 / 42.576 | 7.632 / 7.504; mean **7.568** | **1.208** | **0.808** |
| 16 | 120.832 / 120.720 | 111.872 / 112.096 | 8.960 / 8.624; mean **8.792** | **-0.008** | **1.104** |

Sources: `h200/results/feed_probe_2026-10-29/fp_summary_h200_p1.csv:2-5,10-13,18-21` and `fp_summary_h200_p2.csv:2-5,10-13,18-21`. The rounded prompt values 5.7 / 7.6 / 8.8 are consistent. Math at bs16 is zero within measurement noise, not evidence that its instructions are free.

### 1.2 Timeline decomposition from the c1b stamps

The 0564 stamp build used the same judge seeds and dirty flush. Its total event times at bs1/8/16 were **MEASURED 38.048 / 51.296 / 122.304 us**, close to the uninstrumented feed V1 times **MEASURED 38.064 / 52.080 / 121.888 us** (`stx_c1b_0564.log:6,8,10`; `fp_summary_h200_p1.csv:2,10,18`). That makes the timelines useful for attribution, though individual stamp intervals remain debug-inflated.

| component | bs1 | bs8 | bs16 | label and evidence |
|---|---:|---:|---:|---|
| route duration | 2.240 | 2.272 | 2.656 | **MEASURED**, `stx_c1b_0564.log:6,8,10` |
| first weight = first MMA | 4.000 | 3.904 | 4.400 | **MEASURED**, same lines |
| exposed route after FAST1 | 0 | 0 | 0 | **DERIVED:** route ends before first weight; not an additive saving |
| first B after latest A, median first-B stamp | -0.128 | +1.248 | -0.064 | **DERIVED:** `first_b - a_done_max`, same lines |
| first B after latest A, maximum first-B stamp | +0.736 | +2.304 | +1.888 | **DERIVED:** `first_b_max - a_done_max`, same lines; overlaps the residual, not an additive term |
| B-completion skew | 1.152 | 2.656 | 2.960 | **DERIVED:** `b_done_max - b_done`, same lines |
| grid-join/barrier region | 1.056 | 1.008 | 0.960 | **DERIVED:** `barrier_pass - b_done_max`, same lines; code at `cand_push_c1b.py:3706-3736` |
| **skew + grid-join/barrier tail** | **2.208** | **3.664** | **3.920** | **DERIVED:** sum of preceding two rows |
| **structure not in that tail** | **3.504** | **3.904** | **4.872** | **DERIVED:** mean structure minus tail; startup + per-unit consumer/read/handoff + doneA + in-stream epilogue |
| post-barrier combine max | 0.640 | 0.880 | 0.960 | **MEASURED** `exit_max - barrier_pass` as reported in `problems/moe_w4a16/holes/results/bound.json:12-13,47-48,83-84` |
| flag-reset residue after subtracting feed final | +0.072 | +0.072 | -0.144 | **DERIVED:** combine max minus feed final; estimator difference/noise, so no measurable >0.15 us reset win |

The doneA waits are real source-level dependencies (`cand_push_c1b.py:2373-2387`), and the helper credits a job only after its A epilogue stores (`cand_push_c1b.py:2656-2664`). The negative median A-to-B intervals at bs1/16 mean B work has already begun on some CTAs before the last global A completion; they do not mean negative time. TG is enabled only in the bs1 build (`cand_push_c1b.py:4395-4396`).

### 1.3 The important confound: V3 removes most consumer reads too

This is why the whole residual cannot be called synchronization overhead:

- **DERIVED from source:** c1b's no-math arm still reads all **36 KiB** of codes/scales from shared memory per unit (`cand_push_c1b.py:2395-2442`; the no-math patch only replaces the arithmetic, `dev/probes/feed_probe_2026-10-29/make_probe.py:62-71`). It also writes **4 KiB** of partials and has the helper read those **4 KiB** back per unit (`cand_push_c1b.py:2452-2456,2623-2632`), for **44 KiB/unit** of shared-memory traffic.
- **DERIVED from source:** V3 reads only 16 B per thread on four warps, or **2 KiB/CTA/unit**, then releases the slot (`dev/probes/feed_probe_2026-10-29/fp_stream.py:85-97`). It has no red handoff or expert epilogue.
- **MEASURED:** the maximum per-CTA unit counts are **18 / 30 / 89** at bs1/8/16 (`fp_h200_p1.json:33-37,235-239,437-441`). Thus c1b/V2 carries **792 / 1320 / 3916 KiB** of shared-memory reads+red traffic on the fullest CTA, versus **36 / 60 / 178 KiB** in V3 (**DERIVED**).
- **ESTIMATE:** at the measured 1830 MHz probe clock (`fp_h200_p1.json:2`) and an assumed 128 B/cycle/SM shared-load rate, the extra 42 KiB/unit is **3.30 / 5.51 / 16.34 us** on those fullest CTAs. This is a bandwidth-equivalent model, **not** an exposed-time measurement and **not** an additive saving. At bs16 especially, most of it is hidden under the weight stream; the entire residual is only 4.87 us.

**Attribution limit:** there is no existing per-unit stamp separating full-unit LDS, CTA_SYNC, red handoff, helper epilogue, and doneA stall. Assigning the 5.7-8.8 us wholly to routing/flags/grid barrier would be fabricated precision. The defensible decomposition is the measured **2.21/3.66/3.92 us tail** plus the **3.50/3.90/4.87 us mixed residual** above.

## 2. Candidate changes

### Score arithmetic used below

- **MEASURED MoE baseline times:** bs1/8/16/32/128/256 = **25.08 / 66.24 / 96.59 / 126.90 / 179.53 / 220.61 us** (`problems/moe_w4a16/unitready/profiles/cand_push_c1b.484c98915dbc4045.txt:12-17`). **DERIVED:** MoE gain is `exp(mean(log(t_i/(t_i-s_i))))-1` over the six shapes, matching `problems/moe_w4a16/TASK.md:42`.
- **MEASURED decode inputs:** v2bw4 total shape times (`problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.txt:12-23`) and np2b MoE increments (`problems/decode_layer/rebase/ROOFLINE_np2b.md:239-395`). **ESTIMATE:** decode gains assume the same absolute MoE saving ports to both sliding and full shapes and apply the 46/16 shape weights from `problems/decode_layer/TASK.md:37-52`. These are porting forecasts, not measured stack gains. Candidates are not additive.

### Candidate 1 (top): 4 compute warps + 4 epilogue warps for TINY/TINY2/MID

**Mechanism.** Change the small build from 8 compute + 1 helper to 4 compute + 4 helpers (8 warps total). Each compute warp handles NCH=16 rather than 8, so the units, full weight reads, MMA operations, and DRAM order stay unchanged. Each helper handles `q % 4`; because NRB=4, that helper also owns the corresponding `bb = q % NRB` partial buffer exclusively. The helper reduction now sums 4 rather than 8 partials. This:

1. halves red traffic from 8 KiB to 4 KiB/unit (**DERIVED** from `S.red` and helper loop at `cand_push_c1b.py:2452-2456,2623-2632`);
2. runs up to four unit epilogues concurrently instead of serializing all of them on one warp;
3. reduces the per-unit compute barrier from 256 to 128 threads and follows the probe's proof that four consumer warps can sustain the pure stream.

The A-segment publication must change with it: one helper can no longer infer that all earlier q epilogues are complete. Add a per-segment shared completion counter; the last completed A unit performs the existing fence and doneA credit. Keep all proxy fences, the per-slot protocols, WS_JOIN over all eight warps, and the existing final pass. The float-atomic order was already nondeterministic.

**ESTIMATE:** save **0.7-1.5 / 1.0-2.5 / 2.0-4.0 us** at bs1/8/16, giving **+1.08-2.40% MoE** and **+0.52-1.15% decode**. The wide range reflects the unsplit residual: only part of the red/helper work is exposed.

**Why not a KB do-not-retry item.** This is not WSK-Fh, a deeper ring, last-CTA combine, zgc, per-unit readiness, or split-K. It preserves c1b's units and combines only through the existing helper/grid protocol. No row in `dev/kb/moe_w4a16.md:167-191` tests this role split.

**Main risk / gate.** NCH=16 doubles `x0` from 16 to 32 uint4 values, adding 64 registers before other allocation effects (**DERIVED** from `cand_push_c1b.py:2337-2342`). Starting from **MEASURED 142/141/144 regs** (`cand_push_c1b.preflight.json:59,145,232`), a naive estimate is **ESTIMATE 206-208 regs**. That is under both today's 288-thread cap of 227 and the proposed 256-thread cap of 256; keep 227 as the conservative gate. Only preflight can decide spills and code placement. Reject on any spill, register/occupancy failure, new WAR site, or cold-text regression. Four compute warps may also expose math that eight hid.

### Candidate 2: asynchronous slot release with compute-side refill (`OKC_WSB=0, OKC_WSRF=1`)

**Mechanism.** Use the existing non-WSB path: each warp fences, syncs, and independently arrives on the slot-empty barrier (`cand_push_c1b.py:2468-2472`), then publishes its partial with NW arrivals instead of a CTA-wide WSB barrier. With WSRF=1, compute warp 0 waits for all slot releases and issues the refill (`cand_push_c1b.py:2473-2480`), so the helper remains available for epilogues instead of joining the refill critical path. This removes the per-unit 256-thread `CTA_SYNC` at `cand_push_c1b.py:2455-2456` without weakening any fence.

This is a define-only first experiment. Under the current conditionals it also disables WSBL's compute-side tail (`cand_push_c1b.py:2490-2493,2593-2601`), so the estimate includes that possible loss; do not silently attribute a win/loss to release alone. A follow-up can decouple WSBL from WSB if the mechanism wins.

**ESTIMATE:** save **0.3-0.8 / 0.5-1.2 / 0.8-1.8 us** at bs1/8/16, giving **+0.47-1.17% MoE** and **+0.23-0.55% decode**. It can lose if independent arrivals plus losing WSBL cost more than the barrier.

**Why not a KB do-not-retry item.** The KB rejects fence weakening and fat in-loop DF, not this protocol. No `WSRF=1` experiment appears in the MoE/decode KB or candidate history. It keeps the reviewed non-WSB release path and full correctness gates; it is not M-RINGNS, M-FZ, or M-ZGC.

### No third small-batch build recommended

- Route is hidden by FAST1 (**DERIVED**, section 1.2).
- The skinny final is already only **MEASURED/DERIVED 0.57/0.81/1.10 us**, with all scored final items covered by FINPF (`cand_push_c1b.py:3714-3727,3810-3857`).
- Deeper small rings lost (KB M-RINGNS); per-unit/chunk readiness lost (M-CHUNK); last-arriver and flat grid combines lost (M-FZ/M-ZGC). The remaining grid-join region is only **DERIVED 0.96-1.06 us**, including completion skew and CTA joins, so a new barrier design does not clear the risk bar by itself.

### WGS candidate: PIPE4 for exposed dequant/MMA serialization, not the final

**Mechanism.** Implement the unbuilt PIPE4 design in `wgs_seg`: GS=1, four `af` register buffers (`af[4][1][4]`, same 16 registers as today's `af[2][2][4]`), `ci & 3`, and `wgmma.wait_group 3`; release the previous x slot at `ci == 2`. Current code is at `cand_push_c1b.py:3190-3193,3231-3267`. This increases independent work between dequant and WGMMA retirement without growing the af register budget.

**Evidence and estimate.** Feed math is **MEASURED/DERIVED 7.5-10.5 us at bs32+**, but the earlier WGS probe shows that most judge-routing excess is dequant issue work. The super-additive MMA/dequant interaction is **DERIVED from the measured arms as 1.9 us at judge-like bs256 and 1.7 us at bs128** (`problems/moe_w4a16/bs256/HANDOFF.md:153-185`). Therefore **ESTIMATE** only **0-0.5 / 0.3-1.5 / 0.5-1.9 us** saved at bs32/128/256, or **+0.07-0.35% MoE** and **+0.04-0.22% decode**. Larger gains at N>=32 jobs are nearby-shape protection, not the scored-shape forecast.

**Why not a KB do-not-retry item.** M-B256-PIPE4 is explicitly **NOT BUILT** (`dev/kb/moe_w4a16.md:336`; detailed steps at `problems/moe_w4a16/bs256/HANDOFF.md:139-146`). GS=4's serialization and GS=1-alone's WAR failure do not reject this different buffering/release design. GS=1 alone raised WAR sites to 24 (`problems/moe_w4a16/push/sweep/HANDOFF.md:32-37`), so this is not a safe define-only tweak: require no C751x, no spills, WAR <= 3, 96-112 regs, and cooperative occupancy >= 1 CTA/SM. Compare against the same code with PIPE4 disabled because WGS codegen is sensitive.

**Final-pass decision:** do not spend this candidate on FINC/FIN2/FINSS0/FFPI variants. They respectively lost, spilled, spilled, or were noise (`dev/kb/moe_w4a16.md:334-335,357,378-379`). The feed's **MEASURED/DERIVED 4-8.5 us** final delta does not resurrect those mechanisms.

## 3. Cheapest falsifying probe for Candidate 1

1. **CPU preflight first (no box):** build only the three small variants. Falsify immediately on a spill, >227 regs or lost occupancy, new WAR, or a materially larger cold hot loop. This catches the most likely failure before GPU time.
2. **One H200 process, bs16 judge seed only, 20 rotating rounds:** reuse the feed trace and harness with a **read-only** flush (`torch.sum(flush, dim=0, out=sink)`, per `dev/kb/infra.md:302-307`). Run three arms: current V2f, 4C/4E V2f, and the unchanged V3. Assert identical per-CTA unit order and bytes. This directly tests the mechanism without first building a full production candidate.
3. **Kill rule (pre-registered, ESTIMATE threshold):** if `(4C/4E V2f - V3)` is less than **1.5 us** below the current `V2f - V3`, stop: the red/helper redesign did not remove enough of the mixed residual. If it saves at least 1.5 us, run V1 reference checks and a paired V1 A/B; a no-math win alone is not adoption evidence.

That is one shape, one process, three graph replays per round, and no per-unit stamping. It is the cheapest probe that can refute the central claim rather than merely confirm that the code runs.
