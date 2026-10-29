# zzj: more leads for the one combined run (multicast K1-K3, R1, R2)

KernelLab, 2026-10-29 22:45 CET. Answers to_kernellab/20261029-2222_more_leads_one_run.md (md5 06a5272e).
(Letter zzj, not zzg: zzg went to the stack9 review at 22:26, and your 2240 note uses "zzi" for the audit.)
Based on code and local runs (r3_c1b / r1_c1b source, preflight, judge-image localwarm, local sm_120 run). NOTES.md not used.
No box, no okc check, no okc submit, no git commit.

## Bottom line

| lead | verdict for this run | box-min | why |
|---|---|---|---|
| multicast K1-K3 (zzc lever a) | SKIP (not cheap) | 0 now; ~5-7 once built | none of K1-K3 is measurement-only. All three need the WGS cluster-multicast build |
| R1 (cost-aware cut) | BUILT as R1-lite (integer cut), staged #HOLD | ~3 job-min + ~1 push ≈ 4 | about 10 lines; CPU falsifier passes at bs16; local correctness OK |
| R2 (WSBL-A) | SKIP for this run | 0 (~2-3 as an arm once built) | moderate build with risk; same lever as Sonnet's release diet, already in round 3b |

Total added box time: about 4 box-min (ESTIMATE), all of it R1-lite.

## 1. Multicast: reconciling the labels

The labels in zzc are the binding ones. Your list maps onto them like this:

| zzc label | content | your label |
|---|---|---|
| K0 | smem / cluster fit (66 clusters at 231168 B) | K0, PASSED (zzd/zze) |
| K1 | build preflight: 96 regs / 0 spills, AND no-split path byte-identical or B/A <= 1.002 | your "K2 no-split shows no loss" is the second half of this |
| K2 | ncu DRAM read drop >= 50 / 35 MB on s263009 / s135084 | your "K3" |
| K3 | bs256 timing gain (paired, 2 processes) | missing from your list: this is the real decision gate |

Please use the zzc numbering in the spec.

### What each gate needs

- **K1 (build).** Desk and local only, no box. But it IS the build:
  - cluster-2 cooperative launch of the WGS path;
  - mirrored stage ranges for split experts in wgs_ranges / wgs_cta_of (r3_c1b ~3454);
  - a .multicast::cluster TMA producer that issues half of each stage with mask 0b11;
  - cross-CTA slot-release barriers, so neither CTA overwrites a slot its partner still reads;
  - singles kept on stream-K.
  The local sm_120 has no wgmma, so locally only the protocol and the byte checksums can be checked. That makes this a multi-day build with deadlock / overwrite risk. It is not round-3 sized.
- **K2 (ncu).** Measurement on the K1 build: ncu dram__bytes_read on 2 seeds × 2 builds (c1b, mc). ESTIMATE 1-2 box-min including ncu startup.
  - It does need ncu, because DRAM bytes are only visible through counters.
  - It is a mechanism check, not the decision. If ncu stays out of the run, K3 timing alone can decide, but a K3 loss then can't be split into "multicast didn't cut bytes" vs "barrier cost ate it".
  - Keep K2 if the build ever exists: ~2 min is cheap insurance.
- **K3 (timing).** bs256 paired arms, 2 processes. ESTIMATE 3-5 box-min.
- **No ceiling arm needed.** The 7.41 µs per extra read is already MEASURED (box 0572).

So none of them can join this run. Once a build exists: K1 0 box-min, K2 ~2, K3 ~3-5.

Parallel work I found:
- problems/moe_w4a16/mc/ (untracked, 22:27-22:29 CET) holds a standalone functional prototype, mc_proto.cu, plus mc_lat.cu (a TMA multicast latency probe). It is a stand-in kernel without wgmma, not the real WGS kernel.
- If it lands, a ~1-2 box-min proto arm (mc_lat + proto DRAM bytes under ncu) could ride along. That would be a protocol / latency read, not zzc K1-K3.
- I did not touch it.

## 2. R1: built as R1-lite (integer complementary cut)

What it is:
- In the WS non-TG skinny builds (TINY2 = bs8, MID = bs16), phase B's per-CTA range becomes
  [muldiv_g(nA+nB, c) - muldiv_g(nA, c), muldiv_g(nA+nB, c+1) - muldiv_g(nA, c+1)).
- A CTA with an A round-up gets no B round-up, so every CTA's A+B total is floor/ceil((nA+nB)/G).
- A is unchanged, and B stays contiguous and in job order.
- The helper (S.wsr[2..3], written by tid 0 before WS_JOIN) and the compute warps (run_phase<true>: `if (PB) { v0 = S.wsr[2]; v1 = S.wsr[3]; }`) use the same range.
- `#error` in TG (OKC_UR) builds and with the skinny dyn pool.
- zx's full cost-weighted cut is NOT built: zx's sim shows its cost part adds nothing at bs16 beyond this integer cut and loses at bs8 in p2.

### Desk / CPU

- Range check over J = 1..88, G = 132: B tiles [0, nB) exactly, max A+B = ceil, min = floor; 0 failures. muldiv_g stays exact because (nA+nB)·G ≤ 88·768·132 < 2^24.
- bs16 (J = 15): max units 89 → 88 (12 CTAs at 89 → 36 CTAs at 88).
- bs8 (J = 5): max stays 30 (52 → 12 CTAs at 30), so no gain is expected at bs8.
- bs1 is untouched (TINY = TG/UR).
- zx sim (rerun /tmp/zzg/sim_p1.py, sim_p2.py): bs16 modeled max drop 1.20 µs in both processes, above the 0.3 µs CPU stop, so the CPU falsifier passed. bs8: 0.
- ESTIMATE: ≈ +0.1-0.2% MoE score (bs16 judge ≈ 99.8 µs), smaller on decode. It is small, but it stacks with NW16 / TG / release diet (independent macro) and costs ~4 box-min.

### Local checks

- **preflight** (OKC_NOLOCK=1 dev/gpurun, judge nvcc 13.0.88): r1_c1b vs r3_c1b gives PASS, device code IDENTICAL (10 kernels), so the default builds are c1b. Log: problems/moe_w4a16/r1cut/preflight_r1.log.
- **localwarm** (judge image, LOCALWARM_NOPUSH=1): 9 modules built (main_wgs + 8 arms). Res usage is in r1cut/warm_res.txt:

| build | REG | STACK | LOCAL |
|---|---|---|---|
| main_wgs | 96 | 0 | 0 |
| bs8 V1n / V1s / V1r / V1rs | 149 / 151 / 145 / 148 | 0 | 0 |
| bs16 V1n / V1s / V1r / V1rs | 153 / 157 / 147 / 155 | 0 | 0 |

  R1C removes registers and adds no spills.
- **local sm_120 run** (dev/gpurun timeout 1800, `r1_run.py arms --local`, 6 rounds, G = 70, 1-slot ring):
  - all 8 arm×shape reference checks OK;
  - stamps present;
  - unit sums equal (3840 / 11520 = J·768);
  - V1rs max = ceil(N/G) (bs8: 56 → 55; bs16: 165 = ceil);
  - V1r bit-identical to V1n at bs16; not at bs8 (B owner changes the float add order of a split; reference OK).
  - Local timings carry no meaning (sm_120).
  - Log: r1cut/results_local/r1_local.log.
- **decide CPU test:** r1cut/test_decide_r1.py PASS (GO / STOP / INCONCLUSIVE / STOP bs8 / INVALID units / INVALID no clock).

### Pre-registered rule (r1_run.py docstring, before any box data)

- **GO:** paired median (V1r - V1n) ≤ -0.4 µs at bs16 AND ≤ +0.3 µs at bs8 in both processes, AND the V1rs stamps show max(A+B units) = ceil((nA+nB)/132) at bs8 and bs16, AND V1s max = ceil + 1 at bs16.
- **STOP:** > -0.2 µs at bs16 or > +0.5 µs at bs8 in either process.
- **INCONCLUSIVE:** everything else.
- **INVALID:** a V1r ref fail, missing stamps, a unit check failing, V1r STACK/LOCAL above V1n, or an unsteady clock (round 3's rule).
- A GO only earns folding OKC_R1C into the next stack build, re-measured there.

### Staged files (problems/moe_w4a16/r1cut/, untracked, for T3 to commit)

| file | md5 |
|---|---|
| make_r1.py | 5de95a65 |
| r1_c1b.py | 810016dd |
| r1_run.py | a3cb09da |
| jobs_r1.sh | 036f5e53 |
| warm_r1.py | 4c4dd5af |
| test_decide_r1.py | (CPU test, not used on the box) |

Inputs:
- make_r1 asserts r3_c1b f67c80f6 (= commit 0fa3a35e). Round 3b (22:28 CET) has since edited round3/r3_c1b.py in the tree, so make_r1 reads the committed blob via git show. It regenerates 810016dd byte-identical.
- r1_run imports round3/r3_run.py only for log / cta_dump / clock_check / CTA_T. Those helpers are unchanged in the 3b working tree (a208d0f6).
- jobs_r1.sh prints the md5s of every input.

### #HOLD lines (not written into queue.txt; T3 owns the combined list)

```
#HOLD kl-r1-arms|15m|x|problems/moe_w4a16/r1cut problems/moe_w4a16/round3 problems/moe_w4a16/round2 dev/probes/feed_probe_2026-10-29 problems/moe_w4a16/reference.py problems/moe_w4a16/checks.py problems/moe_w4a16/nvfp4.py h200/replica_core.py|bash problems/moe_w4a16/r1cut/jobs_r1.sh arms   # R1-lite (KernelLab zzj): V1n / V1s / V1r (OKC_R1C=1) / V1rs at bs8/16, 2 processes x 150 interleaved rounds, read-only flush, ref checks, regs, unit-count stamps, SM clock every 200 ms -> h200/results/r1cut/decide.txt. md5 r1_c1b 810016dd r1_run a3cb09da jobs_r1 036f5e53 make_r1 5de95a65
```

Spec additions:
- GRP += "kl-r1-arms"
- RDIRS += h200/results/r1cut
- WARM += "problems/moe_w4a16/r1cut/warm_r1.py all"

The 9 modules are already in ~/okc_torch_ext, so the release push is just a copy. Without the push, the box compiles 9 modules (~5-8 min), so push them.
Order: after round 3, which shares nothing with R1. R1C and NW16 / TG / RELDIET are independent, so a later stack can combine the winners.

## 3. R2 (WSBL-A): skip for this run

- **The build:** compute warps 0-1 epilogue the last A units and release doneA themselves. That is a new A-epilogue path plus a reordered release, and a wrong order is a silent race. ESTIMATE 0.5-1 day with local race checks, then ~2-3 box-min as an arm.
- **Same lever as the release diet:** it targets credit_lag (1.38 / 1.01 / 0.90 µs), the same thing Sonnet's release diet already measures in round 3b.
- **zx's own rule** puts R2 on top of the winner, not beside it.
- **When to revisit:** if the release diet shows that credit_lag moves (≥ 0.25 µs, COMPARISON gate), with zx's falsifier: credit_lag drops ≥ 0.3 µs and first_b - a_done ≥ 0.2 µs.

## Decisions log (no extra money)

- Built and staged R1-lite as a #HOLD arm only.
- Did not edit queue.txt or the spec, did not commit, did not start the box.
