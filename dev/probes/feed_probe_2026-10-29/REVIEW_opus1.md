# Review of the feed probe (29ze §5.2), Opus #1, 2026-10-29

Read-only review of KernelLab's probe. No probe file was edited; I had created no probe files of my own, so there was nothing
to discard. Files checked against MD5SUMS (all match): make_probe 2d17a0c8, fp_c1b 9493ea71, fp_stream 368a775a,
fp_common c05ff021, fp_run 19de5f38, fp_jobs 694f51f0, fp_warm 5c433af3, fp_sass 5559a5b5. Base c1b 832a2eae
(asserted in make_probe.py:35 and fp_common.py:72).

## Verdict: GO WITH FIXES

The probe is sound and V2's untested WGS path is low risk. Two fixes are needed for the pre-registered decisions to mean
what they say: M1 (Rule A at bs32) and M3 (V3's cold start). M2 is required by KernelLab's own 29zg equivalence condition.
All three are small.

## 1. Arm equivalence (29zg)

- **The trace hooks the right sites.** All 5 traced `cp.async.bulk` sites in c1b copy exactly `UNIT_BYTES` = 36,864 B from
  a pointer named `src`, so V3's fixed 36 KB replay unit is exact:
  - c1b:1046 `ring_issue`, :1774 `fat_issue` (fallback build only), :2559 `ws_issue`, :2955 WGS weight producer
    (one unit per stage), :3579 FAST1 pre-issue.
  - The x-ring copy (c1b:3002, no `L2H_SUFFIX`) is correctly not traced: x is not a weight.
- **The unit order is static per CTA in every build the judge shapes use.** The WS skinny builds statically assert no
  dynamic pool (c1b `static_assert(!SKDYN …)`); the WGS ranges are closed-form (`wgs_ranges`). So the trace build's order
  is c1b's order. fp_run.py:109 also re-checks it across two trace runs.
- **The trace build is inert for order and output.** It adds only ATOMG + STG before the TMA issue; the SASS check confirms
  only STG / ATOMG are added, and its output is reference-checked (fp_run.py:107). The extra ~atomic latency per issue only
  shifts the untimed trace run's timing, not the schedule.
- **V3 matches c1b's feed parameters.** It uses c1b's per-CTA lists, ring depth (`MAIN_NS = 3`, c1b:4411), the same L2
  hint (`0x12F0000000000000`, c1b:518; none for TINY's `-DOKC_L2H=0`) and the same grid.
  - The traced lists include repeated addresses where c1b re-reads (split experts at bs256), so the bytes match.
- **V4 has the same byte count** (units x 36,864, fp_stream.py `linear_lists`).
- **Gap: V2's unit order is never traced.** It is equal to c1b's by construction (only math is cut), but 29zg asks for a
  logged byte count and unit-order hash *per arm*, and nothing logs a hash today. -> fix M2.

## 2. V2 correctness on the WGS path (bs32-256)

Low risk:
- **`OKC_WGSX=1` has run on the H200.** It is hard5 / c1b's own dev macro, and it ran in my bs256 tensor-issue probe
  (M-B256-PROBE, "stream" arm, judge-like bs256 plus synthetic N = 8 / 16 / 32 / 64 WGS cases): 219.2 us, no hang.
  That probe had the same null `HGMMA … RZ, gdesc[URZ]` placeholders for the kept fence / commit / wait.
- **`OKC_FPNOMATH` changes only data, never control flow.** It adds a zero-initialized `d` and an XOR fold of the raw
  code / scale words into it. Every wait in the WGS loop is count-based, not value-based:
  - the weight ring full / empty barriers;
  - the x ring and `xready`;
  - `doneAs` (credited after the epilogue's stores, by count);
  - the stream-K fixup counters and designated finishers;
  - the grid barrier.
  Garbage or NaN y values flow through the SwiGLU, the `ss` atomics and the 2-pass final without a branch on their value,
  so a "wrong" V2 cannot hang or deadlock.
- **V2 cannot silently drop work.** UBLKCP counts are identical to c1b in every V2 build (fp_sass), and the code / scale
  LDS stay alive through the XOR fold. That improves on the earlier probe, where `OKC_WGSX=1` alone left the dequant output
  dead (so ptxas was free to drop its inputs).
- **Residual:** the WGS trace build has never run on a GPU (sm_120 cannot). Its per-CTA count at bs256 is about 160 units,
  far below `FPT_CAP` 4096 (fp_run.py:104 asserts it).

## 3. Harness (fp_run.py)

| item | status |
|---|---|
| seeds | judge case seeds (fp_common.py:27-28 = vj_ab JUDGE_SEEDS) |
| cold L2 | 256 MB `add_` before every replay (fp_run.py:84, :151); H200 L2 is 50-60 MB |
| timing | CUDA events around a single graph replay with a sync per replay (fp_run.py:152-156); the same method as our earlier probes |
| interleave | rotating per round (fp_run.py:149); diffs paired per round (fp_run.py:173) |
| rounds | 100 on the box |
| V1 check | V1 and the trace build reference-checked; V2 outputs are garbage by design (not checked) |
| V1 graph | the moe_fused launch only: `topk_ids` is already int32 (reference.py:81) and is 256-B aligned, so no conversion / clone node. Cooperative launch mode 1 reaches the probe builds too (c1b:4441 calls `okc_set_coop(1)` on every built extension) |
| cold prepare (KB 0626) | fp_run has no deadlines or skip paths, so a cold first job only costs minutes, not validity. A warm-up first is still right: it also compiles anything not pushed |
| processes | ONE process. The orchestrator's spec said "several processes" -> fix S3 |

## 4. Mapping to the pre-registered rules

V2 keeps not only the epilogue but also the **final combine** and the WGS gather. So V2-V3 contains work that no
barrier-free redesign removes. MEASURED sizes (c1b stamps, box 0564, judge seeds):

| bs | in V2-V3 but not barrier-free-recoverable | effect on Rule A |
|---|---|---|
| 1 / 8 / 16 | single-pass FINCOL final 0.6-1.0 us + epilogue stores + x / inter loads | inflates V2-V3 by ~0.6-1 us -> toward a false "keep open" |
| 32 | 2-pass final **4.0 us** + gather 2.3 us + epilogue | V2-V3 will be >= 1.5 us whatever barrier-free can do: **Rule A cannot fire at bs32** |
| 128 / 256 | 2-pass final 3.9-7.6 us + ~5-10 MB of y / inter / fixup writes | (no rule) |

Opposite bias (toward a false "drop", the dangerous direction): V3 / V4 start late.
- Each CTA's producer loads `off[b]`, then `addrs[off[b]]`: two dependent cold loads after the flush before the first TMA
  issue (fp_stream.py:42 and :57).
- ptxas hoists later address loads above the empty-slot wait (I checked the sm_90a SASS: LDG at 0x590 before TRYWAIT at
  0x660), so only the start pays.
- c1b's first issue waits on one routing load. So V3 is ~one cold DRAM latency late (ESTIMATE ~0.6-0.9 us), which
  understates V2-V3 at every shape. Against a 1.5 us threshold that matters.

Rule B: V3 keeps c1b's per-CTA imbalance and V4 splits evenly (README caveat 5). So V3-V4 >= 5 us could come from
scheduler imbalance, which a prepare() repack cannot fix.

**Stamps:** not needed for the decision if M1 is done. Without M1, V2's barrier-pass and exit stamps (write-only) would be
needed to subtract the final at bs32.

## 5. Fixes (KernelLab owns the files; through the orchestrator)

- **M1 (must): V2f arm, final compiled out.**
  - make_probe.py: wrap fp_c1b.py:3780-3870 (the `#if OKC_WGS && OKC_WGSFINSS` 2-pass final through the FINCOL block's
    `#endif`) in `#if !OKC_FPNOFIN … #endif`. Keep the grid barrier and the flag zeroing before it.
  - fp_common.py:89-104: add `v2f_defines` = V2 + `-DOKC_FPNOFIN=1`.
  - fp_run.py:138-145: add arm "V2f"; report V2-V2f (= the final) and V2f-V3.
  - fp_run.py:211: evaluate Rule A on **V2f-V3**.
- **M2 (must, 29zg): per-arm order hash + bytes.**
  - fp_run.py:117-121: log the sha1 of the flattened per-CTA address list and `nbytes`.
  - fp_common.py:89-104 + fp_run.py:96-107: build and run a V2+trace build (`V2_EXTRA + TRACE_EXTRA`) once per shape, and
    assert its lists == the trace build's lists (log `v2_order_same`, `v2_bytes`).
  - Log V3's input hash (= the trace hash, from `a3`) and V4's byte count.
- **M3 (must, avoids a false Rule-A drop): V3 / V4 start dependency.**
  - fp_stream.py:42 / :57 + `csr()`: give each CTA a fixed-stride table (`addrs[b * CAP + i]`, CAP = max per-CTA count), or
    pass each CTA's first NS addresses in a separate header loaded with `off`.
  - Then the first TMA issue needs one cold load, not two dependent ones. V3 and V4 share the change, so V3-V4 is unaffected.
- **S1 (should, Rule B): arm V4b.**
  - Contiguous addresses with c1b's per-CTA unit **counts** (fp_stream.py `linear_lists` variant).
  - V3-V4b = order / layout (what a repack can fix); V4b-V4 = imbalance.
  - Apply Rule B to V3-V4b.
- **S2:** fix Rule B's reading to "both" before the run (fp_run.py:217-218 report both today; README.md:27-28).
- **S3:** two processes. fp_jobs.sh:15 `run` -> run fp_run.py twice (or `FP_PROCS=2`), with results in two files; the
  decision needs both to agree on the side of each threshold.
- **S4:** README.md:32 says `remote_dev.sh queue okc-h200`. The dev box is **okc-h200p**; use the next_window line format
  (the staged lines below).

## 6. Queue lines (staged #HOLD at the end of h200/next_window/queue.txt)

- **Line 1 = throwaway warm-up.**
  - It builds every probe extension into the box cache (`fp_warm.py`) and runs a 3-round bs1 + bs32 pass, which touches
    the GPU cold (KB 0626).
  - It writes the same output files, which line 2 then rewrites.
- **Line 2 = the fp29 run.**
- **Push first if possible.** If the VM is RUNNING when you release, push the PC builds first:
  `LOCALWARM_NOPUSH=0 bash dev/probes/feed_probe_2026-10-29/fp_jobs.sh build`. They are already built in ~/okc_fp29_ext,
  so it is a pure push. Then line 1 takes ~2-3 min instead of ~10-15.
- **Box minutes (ESTIMATE):**
  - warm-up 3 (pushed) / 10-15 (not pushed);
  - run 4-6 (README), or 8-12 with S3's two processes;
  - total ~10-25 min.
- **If KernelLab applies M1-M3 / S1,** the md5s change. Re-push and update the comment line before release.

## Re-check 29zh (Opus #1, 2026-10-29 14:21 UTC; desk, read-only)

md5s verified on disk: fp_c1b 75e58aaf, fp_stream 97e6ea4a, fp_run f95045f0, fp_jobs fb4c845c, fp_common 778ea4db,
make_probe ddaaa8b6, README e2651af3.

**Verdict: CLEAN, no blockers.** Two optional nits are listed at the end.

- **M1 (V2f), make_probe.py:88-98: correct.**
  - The wrap covers the whole final chain, from `// final:` (WGSFINSS 2-pass, FINCOL / FINPF, plain) to its `#endif`
    (fp_c1b.py:3785-3925). The original `#endif` is re-emitted inside the new block, so the preprocessor is balanced.
  - Kept before it: the grid barrier (atomicAdd + acquire poll) and the per-launch flag reset.
  - After it only `DBG(5)` (debug builds only) and the kernel end remain. There is no cross-CTA wait after the barrier, so
    V2f cannot hang on WGS (the producers have already returned; the consumers exit).
  - The FINPF pre-barrier prefetch of pos / topk_w stays but is now dead (harmless).
  - The asserts keep weight TMA sites and sync state out of the cut region, and the `#error` prevents V2f without V2.
- **M2 (equivalence), fp_run.py:131-180: correct and loud.**
  - V2 + FPT runs on V2's own scratch and its per-CTA lists must equal c1b's trace (`v2_order_same`).
  - V3's device table is read back and *asserted* equal to the trace.
  - All arms must have one byte count, and V4b must have c1b's per-CTA counts.
  - A failed `equiv_ok` turns the rule it touches into "INVALID (equiv)" (fp_run.py:270-277), and `--agree` exits 1
    (fp_run.py:300-303).
  - V2f's hash = V2's by the make_probe.py assert (no load site in the cut region): acceptable.
- **M3 (start), fp_stream.py:43-90: correct.**
  - `n` and the first NS addresses come from the CTA's 128 B-aligned row in one go (row[0..NS], stride >= 1+6 so NS = 6
    fits), loaded before the mbarrier init.
  - The first TMA issue now waits on one cold load: the same depth as c1b's FAST1 first issue (one routing load) and
    earlier than WGS's first weight issue.
  - V3 / V4 / V4b / V3d / V4d share it.
- **S1 + rules, fp_run.py:255-281: correct.**
  - V4b = contiguous with c1b's per-CTA counts (fp_stream.py `linear_lists_counts`).
  - Rule A on V2f-V3 at bs 1 / 8 / 16 / 32. Rule B on V3-V4b with "both" (bs16 AND bs32).
  - Each rule is gated on `equiv_ok` for exactly the shapes it reads. The old diffs are kept as info keys.
- **S3, fp_jobs.sh:15-25: correct.**
  - Two processes in sequence (FP_PROC tags p1 / p2) under timeouts of 1200 + 540 s = 1740 s, inside the 30 min slot
    (normal case ~6-10 min).
  - Stale p1 / p2 files are removed first. `--agree` needs >= 2 files and the same side of each threshold.
  - Exit 1 on any failure.
- **Name hashing, make_probe.py:42-45: correct.**
  - Only names over 190 chars become `okc_moe_w4a16_fp29_long<sha1[:16]>_sm<arch>`, deterministically, so localwarm
    pushes still hit.
  - c1b's own (V1) names are untouched.
- **Queue lines 266 / 267 match the new CLI.**
  - 266: `fp_warm.py` builds all four probe builds per dispatch build via the updated `all_builds`, plus `okc_fp29_stream2`.
    Then `FP_SHAPES=1,32 FP_ROUNDS=3 fp_jobs.sh run` runs two short processes plus `--agree`; with a shape subset the
    rules stay unset, but an equivalence failure still exits 1, which is a useful early signal.
  - 267: `fp_jobs.sh run`.
  - The comment line 264 already carries the new md5s.

Nits (optional, non-blocking; both conditions are logged and expected true):
- N1, fp_run.py:174-177: `equiv_ok` does not include `trace_repeat_same_order`. If c1b's trace were ever
  non-deterministic, comparing V2 / V3 against run 1 would pass or fail by chance. Add it to `equiv_ok`.
- N2, fp_run.py:128-129 and :150-152: a V1 or trace-build reference failure is logged loudly (FP_V1_REF_FAIL /
  FP_TRACE_REF_FAIL) but does not mark the rules INVALID. Consider gating `eqok` on `v1_ref_ok` and `trace_build_ref_ok`.

Still true: the WGS shapes and every sm_90a binary have never run on a GPU. The first box run is their first execution.
The WGS V2 path's safety argument (count-based waits only; `OKC_WGSX=1` ran on the H200 in M-B256-PROBE) is unchanged.
